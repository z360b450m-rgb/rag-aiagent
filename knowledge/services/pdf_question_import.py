"""MinerU 的错题结构化入口：保留原图、原文位置和跨页状态，不调用写入工具。"""
from __future__ import annotations

import base64
from difflib import SequenceMatcher
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time

import pdfplumber
import pypdfium2 as pdfium

from knowledge.core.env import load_project_env

load_project_env()
_parse_lock = threading.Lock()
MAX_FILE_BYTES = 100 * 1024 * 1024
MAX_PAGES = 300


class PdfParseCancelled(Exception):
    """用户已取消解析，不再生成可展示的草稿。"""

NUMBER = re.compile(r'^\s*(?:第\s*(\d{1,3})\s*题|[（(](\d{1,3})[)）]|(\d{1,3})[.．、)）])\s*(\S.*)', re.S)
OPTION = re.compile(r'^\s*([A-H])[.．、:：)）]\s*(\S.*)', re.S)
SECTION = re.compile(r'^[（(][一二三四五六七八九十]+[)）]$')
SHARED = re.compile(r'(?:阅读|根据|结合|依据).*(?:材料|文章|资料|案例|图表).*(?:回答|完成|下列|以下)')
RANGE = re.compile(r'(\d{1,3})\s*[—\-～~至]\s*(\d{1,3})\s*题')
NOISE_TYPES = {'header', 'footer', 'page_number'}
FIELD_NAMES = {
    '正确答案':'correct_answer', '参考答案':'correct_answer', '答案':'correct_answer',
    '我的答案':'student_answer', '学生答案':'student_answer', '你的答案':'student_answer',
    '答案与解析':'answer_explanation', '参考答案与解析':'answer_explanation',
    '答案及解析':'answer_explanation', '答案解析':'answer_explanation',
    '解析':'explanation', '解答':'explanation', '解题过程':'explanation',
}
_LABELS = '|'.join(sorted(FIELD_NAMES, key=len, reverse=True))
FIELD_MARKER = re.compile(
    rf'(?<![\w\u4e00-\u9fff])(?:[【\[]\s*(?P<bracket>{_LABELS})\s*[】\]]\s*[:：·•]?'
    rf'|(?P<plain>{_LABELS})\s*[:：·•])\s*')
FIELD_HEADING = re.compile(rf'^\s*(?P<label>{_LABELS})\s*(?:[:：·•]\s*(?P<value>.*))?$')
CHOICE_VALUE = re.compile(r'^([A-H](?:\s*[,，、/ ]?\s*[A-H])*)(?=$|[\s。．.;；:：、，,])')
QUESTION_HEADING = re.compile(r'^\s*(?:题目|试题|题干)\s*[:：]?\s*$')
EXPORT_HEADING = re.compile(r'^\s*第\s*(\d+)\s*组(?:\s*[·•.．、].*)?$')
SOURCE_HEADING = re.compile(r'^\s*\d{4}\s*年?\s*(?:国考|省考)\s*[·•].*$')
# 接收端 ParsedDraft 使用 extra='forbid'；诊断字段不能扩展同一个 v1 协议。
DRAFT_V1_FIELDS = ('schema_version', 'filename', 'source_sha256', 'page_count', 'mineru_version',
                   'groups', 'questions', 'assets', 'notices')
QUESTION_V1_FIELDS = ('key', 'source_number', 'title', 'stem', 'kind', 'options', 'asset_keys',
                      'group_key', 'source_pages', 'source_block_ids', 'correct_answer',
                      'explanation', 'student_answer', 'warnings', 'answer_status', 'option_mode')


def draft_v1_payload(result):
    """只返回 v1 题目协议的业务字段，内部来源和归并诊断保存在任务目录。"""
    payload = {key:result[key] for key in DRAFT_V1_FIELDS}
    payload['questions'] = [{key:question[key] for key in QUESTION_V1_FIELDS}
                            for question in result['questions']]
    notices = list(result['notices'])
    if len(notices) > 30:
        notices = notices[:29] + [f'另有 {len(notices)-29} 条校对提示，请结合原 PDF 逐页核对答案和解析。']
    payload['notices'] = notices
    return payload


def _save_structure_diagnostics(output, result):
    diagnostics = {
        'schema_version':'pdf-question-diagnostics-v1',
        'source_sha256':result['source_sha256'],
        'questions':[{key:question[key] for key in (
            'key', 'source_number', 'source_scope', 'field_sources', 'answer_candidates', 'asset_roles')
            if key in question} for question in result['questions']],
        'unassigned_blocks':result.get('unassigned_blocks', []),
        'notices':result['notices'],
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / 'structure_diagnostics.json').write_text(
        json.dumps(diagnostics, ensure_ascii=False, indent=2), encoding='utf-8')


def _leading_field(text):
    marker = FIELD_MARKER.match(text.strip())
    if marker:
        return FIELD_NAMES[marker['bracket'] or marker['plain']]
    heading = FIELD_HEADING.fullmatch(text.strip())
    return FIELD_NAMES[heading['label']] if heading else None


def _has_image_options(block, page_layout, stem):
    """仅在选择图形的题干和组合图布局同时存在时确认整图选项，不推造字母或裁图。"""
    if not re.search(r'(?:下列|以下|所给).*(?:图|选项).*(?:最能|最符合|选择|正确|规律|反映)', stem):
        return False
    for para in page_layout.get('para_blocks', []):
        bbox = para.get('bbox', [])
        if para.get('type') != 'image' or len(bbox) != 4 or sum(
                abs(a-b) for a,b in zip(bbox, block['_bbox'])) >= 12:
            continue
        regions = para.get('sub_images', [])
        if 2 <= len(regions) <= 8 and all(
                isinstance(region.get('bbox'), list) and len(region['bbox']) == 4 and
                all(isinstance(v, (int, float)) for v in region['bbox']) and
                0 <= region['bbox'][0] < region['bbox'][2] <= 1 and
                0 <= region['bbox'][1] < region['bbox'][3] <= 1 for region in regions):
            return True
    return False


def _logical_blocks(block):
    """同一布局块里的题目、答案标题和下一题仍有独立的语义边界。"""
    if block.get('type') not in {'text', 'list'}:
        return [block]
    parts, lines = [], []
    for line in block['_text'].splitlines():
        if lines and (NUMBER.match(line) or QUESTION_HEADING.fullmatch(line) or
                      FIELD_HEADING.fullmatch(line) or EXPORT_HEADING.fullmatch(line)):
            parts.append({**block, '_text':'\n'.join(lines)})
            lines = []
        lines.append(line)
    if lines:
        parts.append({**block, '_text':'\n'.join(lines)})
    return parts


def _record_field_source(question, field, text, source):
    if source is None or not text.strip():
        return
    evidence = {**source, 'text':text.strip()}
    sources = question.setdefault('field_sources', {}).setdefault(field, [])
    if evidence not in sources:
        sources.append(evidence)


def _append_field(question, field, value, source=None, explicit=False):
    value = value.strip()
    if not value:
        return
    if field in {'correct_answer', 'student_answer'}:
        choice = CHOICE_VALUE.match(value)
        if choice:
            answer = ''.join(re.findall('[A-H]', choice[1]))
            remainder = value[choice.end():].lstrip(' \t。．.;；:：、，,')
        else:
            answer, remainder = value, ''
        _record_field_source(question, field, choice[1] if choice else value, source)
        previous = question[field]
        if previous and not choice and not explicit:
            # 主观题参考答案可以有多个段落；续文不构成第二个冲突答案。
            question[field] += '\n' + answer
        elif previous and previous != answer:
            question.setdefault('answer_candidates', {}).setdefault(field, [previous])
            if answer not in question['answer_candidates'][field]:
                question['answer_candidates'][field].append(answer)
            warning = '原文答案存在冲突，请核对' if field == 'correct_answer' else '原文作答存在冲突，请核对'
            if warning not in question['warnings']:
                question['warnings'].append(warning)
        else:
            question[field] = answer
        # 选择答案后的正文和跨块续文属于解析，不能拼成一个超长答案。
        if choice:
            question['_field'] = 'explanation'
        if remainder:
            _append_field(question, 'explanation', remainder, source)
        return
    question[field] += ('\n' if question[field] else '') + value
    _record_field_source(question, field, value, source)


def run_mineru(source: Path, output: Path, cancel_check=None) -> Path:
    """串行使用本地模型；限制耗时，避免本地健康检查走 Windows 系统代理。"""
    executable = Path(sys.executable).parent / ('mineru.exe' if os.name == 'nt' else 'mineru')
    if not executable.is_file():
        raise ValueError('当前服务环境缺少 MinerU，请安装 PDF 导入依赖')
    env = os.environ.copy()
    bypass = ','.join(filter(None, [env.get('NO_PROXY', ''), 'localhost', '127.0.0.1']))
    env.update(NO_PROXY=bypass, no_proxy=bypass, MINERU_LOCAL_API_STARTUP_TIMEOUT_SECONDS='45',
               MINERU_TASK_RESULT_TIMEOUT_SECONDS='900')
    output.mkdir(parents=True, exist_ok=True)
    command = [str(executable), '-p', str(source), '-o', str(output), '-b', 'hybrid-engine',
               '-m', 'auto', '--effort', 'high', '--image-analysis', 'true']
    if not _parse_lock.acquire(timeout=5):
        raise ValueError('MinerU 正在处理其他 PDF，请稍后重试')
    try:
        if cancel_check is not None:
            cancel_check()
        # 文件日志防止管道缓冲阻塞；诊断不返回配置或模型凭证。
        with (output / 'mineru.log').open('w', encoding='utf-8') as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
            try:
                if cancel_check is None:
                    code = process.wait(timeout=960)
                else:
                    deadline = time.monotonic() + 960
                    while True:
                        cancel_check()
                        try:
                            code = process.wait(timeout=min(0.5, max(0.01, deadline - time.monotonic())))
                            break
                        except subprocess.TimeoutExpired:
                            if time.monotonic() >= deadline:
                                raise
            except Exception as exc:
                if os.name == 'nt':
                    subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'], capture_output=True)
                else:
                    process.terminate()
                process.wait(timeout=15)
                if isinstance(exc, subprocess.TimeoutExpired):
                    raise ValueError('MinerU 解析超时，请拆分文件后重试') from exc
                raise
        if code:
            raise ValueError('MinerU 未完成解析，请检查模型服务和任务日志')
        matches = list(output.rglob(source.stem + '_content_list.json'))
        if len(matches) != 1:
            raise ValueError('MinerU 未返回唯一的结构化产物')
        return matches[0]
    finally:
        _parse_lock.release()


def validate_pdf(source: Path):
    if not source.is_file() or source.stat().st_size > MAX_FILE_BYTES:
        raise ValueError('PDF 文件不存在或超过 100 MB')
    if not source.read_bytes()[:1024].lstrip().startswith(b'%PDF-'):
        raise ValueError('文件不是有效的 PDF')
    try:
        with pdfplumber.open(source) as document:
            if not 1 <= len(document.pages) <= MAX_PAGES:
                raise ValueError('PDF 页数需为 1—300 页，请拆分较长文件')
            return len(document.pages)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError('PDF 无法读取或需要解密') from exc


def _native_text(page, bbox):
    """按原 PDF 字符坐标恢复文字；没有原生文字时保留 MinerU OCR。"""
    x0, y0, x1, y1 = bbox
    chars = [c for c in page.chars if x0-2 <= (c['x0']+c['x1'])/2 <= x1+2 and
             y0-2 <= (c['top']+c['bottom'])/2 <= y1+2]
    lines = []
    for char in sorted(chars, key=lambda c: (round(c['top']/3), c['x0'])):
        if not lines or abs(char['top']-lines[-1][0]) > 3:
            lines.append([char['top'], []])
        lines[-1][1].append(char)
    return '\n'.join(''.join(c['text'] for c in sorted(row[1], key=lambda c:c['x0'])) for row in lines).strip()


def _block_text(block):
    if block.get('type') == 'list':
        return '\n'.join(str(item) for item in block.get('list_items', []))
    return str(block.get('text', '')).strip()


def _append_question_text(question, text, source=None):
    """逐行保留显式字段；同块选项及跨块解析正文不能落到题干里。"""
    for line in text.splitlines():
        markers = list(FIELD_MARKER.finditer(line))
        heading = FIELD_HEADING.fullmatch(line) if not markers else None
        if heading:
            field = FIELD_NAMES[heading['label']]
            question['_field'] = 'explanation' if field == 'answer_explanation' else field
            if heading['value']:
                _append_field(question, 'correct_answer' if field == 'answer_explanation' else field,
                              heading['value'], source, explicit=True)
            continue
        prefix = line[:markers[0].start()] if markers else line
        # 解析内的“A. …”是论证文字，不是新增选项。
        if question.get('_field', 'stem') == 'stem' and OPTION.match(prefix):
            options = list(re.finditer(r'(?:^|\s)([A-H])[.．、:：)）]\s*', prefix))
            for index, option in enumerate(options):
                key = option[1]
                end = options[index+1].start() if index+1 < len(options) else len(prefix)
                value = prefix[option.end():end].strip()
                question['options'].append({'key':key,'text':f'图中选项 {key}' if value == key else value})
                _record_field_source(question, 'options', prefix[option.start():end], source)
            question['kind'] = 'choice'
        else:
            _append_field(question, question.get('_field', 'stem'), prefix, source)
        for index, marker in enumerate(markers):
            field = FIELD_NAMES[marker['bracket'] or marker['plain']]
            end = markers[index+1].start() if index+1 < len(markers) else len(line)
            value = line[marker.end():end].strip()
            question['_field'] = 'explanation' if field == 'answer_explanation' else field
            if value:
                _append_field(question, 'correct_answer' if field == 'answer_explanation' else field,
                              value, source, explicit=True)


def structure_pdf(source: Path, content_list: Path, original_name: str) -> dict:
    """Content List + 原页位置 → 可编辑草稿。公开字段不含最终业务ID。"""
    middle_path = content_list.with_name(content_list.name.replace('_content_list.json', '_middle.json'))
    middle = json.loads(middle_path.read_text(encoding='utf-8'))
    if not str(middle.get('_version_name', '')).startswith('3.') or middle.get('_backend') not in {'hybrid','vlm','pipeline'}:
        raise ValueError('不支持的 MinerU 输出协议，请检查安装版本')
    items = json.loads(content_list.read_text(encoding='utf-8'))
    if not isinstance(items, list):
        raise ValueError('MinerU 内容列表格式无效')
    assets, questions, groups, notices = {}, [], [], []
    unassigned_blocks = []
    repaired = 0
    renderer = pdfium.PdfDocument(str(source))
    try:
        with pdfplumber.open(source) as document:
            if len(middle.get('pdf_info', [])) != len(document.pages):
                raise ValueError('MinerU 输出页数与原 PDF 不一致')
            normalized = []
            scope_headers = {}
            for index, item in enumerate(items):
                if item.get('type') in NOISE_TYPES:
                    # 有些导出文件把组号/年份标成页眉；它们是归并作用域，不能当正文丢弃。
                    header = _block_text(item)
                    if item.get('type') == 'header' and isinstance(item.get('page_idx'), int) and (
                            EXPORT_HEADING.fullmatch(header) or SOURCE_HEADING.fullmatch(header)):
                        scope_headers.setdefault(item['page_idx'], []).append(header)
                    continue
                page_idx = item.get('page_idx')
                if not isinstance(page_idx, int) or not 0 <= page_idx < len(document.pages):
                    raise ValueError('MinerU 返回了无效页码')
                page = document.pages[page_idx]
                box = item.get('bbox')
                if not isinstance(box, list) or len(box) != 4 or any(not isinstance(v,(int,float)) for v in box):
                    raise ValueError('内容块缺少可核对的布局坐标')
                if not (0 <= box[0] < box[2] <= 1000 and 0 <= box[1] < box[3] <= 1000):
                    raise ValueError('内容块坐标不合法')
                bbox = [box[0]*page.width/1000, box[1]*page.height/1000,
                        box[2]*page.width/1000, box[3]*page.height/1000]
                block = {**item, 'id':f'p{page_idx+1}-b{index}', '_bbox':bbox, '_text':_block_text(item)}
                if item.get('type') in {'text','list'}:
                    native = _native_text(page, bbox)
                    if native:
                        if native != block['_text']:
                            repaired += 1
                        block['_text'] = native
                normalized.append(block)
            page_groups = {}
            for block in normalized:
                page_groups.setdefault(block['page_idx'], []).extend(_logical_blocks(block))

            def make_asset(block):
                raw_image = (content_list.parent / block['img_path']).resolve()
                if not raw_image.is_relative_to(content_list.parent.resolve()) or not raw_image.is_file():
                    raise ValueError('题图文件缺失或引用超出任务目录')
                # 源图覆盖区域优先：补回被 MinerU 移入 caption 的图例和轴标签。
                page = document.pages[block['page_idx']]
                bbox = list(block['_bbox'])
                area = (bbox[2]-bbox[0])*(bbox[3]-bbox[1])
                for image in page.images:
                    other = [image['x0'], image['top'], image['x1'], image['bottom']]
                    overlap = max(0,min(bbox[2],other[2])-max(bbox[0],other[0]))*max(0,min(bbox[3],other[3])-max(bbox[1],other[1]))
                    other_area = (other[2]-other[0])*(other[3]-other[1])
                    if overlap >= area*.65 and other_area <= area*4:
                        bbox = [min(bbox[0],other[0]),min(bbox[1],other[1]),max(bbox[2],other[2]),max(bbox[3],other[3])]
                # 扫描页/矢量图使用原布局中的 caption/footnote 范围。
                for para in middle['pdf_info'][block['page_idx']].get('para_blocks', []):
                    pbox = para.get('bbox', [])
                    if len(pbox)==4 and sum(abs(a-b) for a,b in zip(pbox, block['_bbox'])) < 12:
                        for child in para.get('blocks', []):
                            cb = child.get('bbox', [])
                            if len(cb)==4:
                                bbox = [min(bbox[0],cb[0]),min(bbox[1],cb[1]),max(bbox[2],cb[2]),max(bbox[3],cb[3])]
                bbox = [max(0,bbox[0]-2),max(0,bbox[1]-2),min(page.width,bbox[2]+2),min(page.height,bbox[3]+2)]
                bitmap = renderer[block['page_idx']].render(scale=2)
                image = bitmap.to_pil().convert('RGB').crop(tuple(round(v*2) for v in bbox))
                buffer = io.BytesIO()
                image.save(buffer, format='JPEG', quality=95)
                data = buffer.getvalue()
                digest = hashlib.sha256(data).hexdigest()
                asset_key = 'asset-'+digest[:24]
                assets[asset_key] = {'key':asset_key, 'sha256':digest, 'mime':'image/jpeg',
                    'width':image.width,'height':image.height,'page_number':block['page_idx']+1,
                    'bbox':bbox,'content_base64':base64.b64encode(data).decode('ascii')}
                if sum(len(a['content_base64']) for a in assets.values()) > 45*1024*1024:
                    raise ValueError('题目图片过多，请拆分 PDF 后导入')
                bitmap.close()
                return asset_key

            active_group, active_question = None, None
            pending_blocks=[]
            reference_section=False
            export_section, source_label = '', ''
            orphan_reference = False

            def apply_scope_header(text):
                nonlocal export_section, source_label, active_group, active_question
                nonlocal pending_blocks, reference_section, orphan_reference
                export = EXPORT_HEADING.fullmatch(text)
                if export:
                    changed = export_section != export[1]
                    if changed:
                        export_section, source_label = export[1], ''
                elif SOURCE_HEADING.fullmatch(text):
                    label = re.sub(r'\s+', '', text)
                    changed = bool(source_label and source_label != label and not export_section)
                    source_label = label
                else:
                    return False
                if changed:
                    active_group = active_question = None
                    pending_blocks = []
                    reference_section = orphan_reference = False
                return True

            def attach_text(question, block, text):
                question['source_pages'] = sorted(set(question['source_pages']+[block['page_idx']+1]))
                if block['id'] not in question['source_block_ids']:
                    question['source_block_ids'].append(block['id'])
                _append_question_text(question, text, {
                    'block_id':block['id'], 'page_number':block['page_idx']+1,
                    'bbox':block['_bbox'],
                })

            def keep_unassigned(block, reason):
                unassigned_blocks.append({'block_id':block['id'], 'page_number':block['page_idx']+1,
                    'bbox':block['_bbox'], 'role':'answer_or_explanation', 'text':block['_text'],
                    'reason':reason})
                notices.append(f"第 {block['page_idx']+1} 页答案/解析待核对：{reason}（{block['_text'][:60]}）")

            def reference_target(source_number):
                scope = (export_section, source_label)
                candidates = [q for q in questions if q['source_number'] == source_number and q['_scope'] == scope]
                if not reference_section:
                    # 紧跟当前题的解析有明确位置依据；集中答案不能默认匹配最后一道同号题。
                    if active_question in candidates:
                        return active_question
                    if active_group:
                        candidates = [q for q in candidates if q['group_key'] == active_group['key']]
                return candidates[0] if len(candidates) == 1 else None

            for page_idx, blocks in page_groups.items():
                body = '\n'.join(b['_text']+' '+str(b.get('image_caption', [])) for b in blocks)
                # 宣传末页不能续接上一题；不扫描或访问二维码。
                if ('扫一扫' in body or '扫描二维码' in body) and not any(OPTION.match(line) for b in blocks for line in b['_text'].splitlines()):
                    if not any(NUMBER.match(b['_text']) and '题' not in b['_text'][:10] for b in blocks if b.get('type')=='text'):
                        continue
                if page_idx == 0 and not any(OPTION.match(line) for b in blocks for line in b['_text'].splitlines()):
                    if not any(NUMBER.match(b['_text']) for b in blocks) and (original_name.removesuffix('.pdf') in body or '下载' in body):
                        continue
                # MinerU 可能把页眉放在本页正文之后；先读作用域，但保持正文原阅读顺序。
                for header in sorted(scope_headers.get(page_idx, []), key=lambda v: not bool(EXPORT_HEADING.fullmatch(v))):
                    apply_scope_header(header)
                for block in blocks:
                    kind, text = block.get('type'), block['_text']
                    if kind in {'text', 'list'}:
                        if apply_scope_header(text):
                            continue
                        if QUESTION_HEADING.fullmatch(text):
                            reference_section = orphan_reference = False
                            if active_question:
                                active_question.pop('_field', None)
                            continue
                    captions = [str(v) for k in ('image_caption','chart_caption','table_caption') for v in block.get(k, [])]
                    section = next((v for v in [text,*captions] if SECTION.match(v.strip())), '')
                    shared = bool(SHARED.search(text)) and not NUMBER.match(text)
                    number = NUMBER.match(text) if kind in {'text','list'} else None
                    heading = FIELD_HEADING.fullmatch(text.strip())
                    empty_marker = FIELD_MARKER.fullmatch(text.strip())
                    heading_field = (FIELD_NAMES[heading['label']] if heading and not heading['value'] else
                                     FIELD_NAMES[empty_marker['bracket'] or empty_marker['plain']] if empty_marker else None)
                    if heading_field in {'correct_answer','answer_explanation'}:
                        reference_section=True
                        orphan_reference = False
                        if active_question:
                            attach_text(active_question, block, text)
                        continue
                    # 答案角色必须先于新题边界：116.【答案】B 不是另一道第116题。
                    numbered_field = _leading_field(number.group(4)) if number else None
                    bare_reference = bool(number and reference_section and CHOICE_VALUE.match(number.group(4)))
                    if number and (numbered_field or bare_reference):
                        source_number = next(v for v in number.groups()[:3] if v)
                        active_question = reference_target(source_number)
                        orphan_reference = active_question is None
                        if active_question:
                            if bare_reference:
                                active_question['_field'] = 'correct_answer'
                            attach_text(active_question, block, number.group(4))
                        else:
                            keep_unassigned(block, f'题号 {source_number} 缺少唯一的题目归属')
                        continue
                    if number and active_question and active_question.get('_field') == 'explanation':
                        body = number.group(4)
                        if not re.search(r'[?？]|[（(]\s*[)）]', body) and re.match(
                                r'^(?:先|再|首先|其次|由|代入|因此|所以|可得|可知|列式|计算得|根据(?:公式|题意|条件))', body):
                            attach_text(active_question, block, text)
                            continue
                    if kind in {'text', 'list'} and not number and _leading_field(text):
                        if active_question and not orphan_reference:
                            attach_text(active_question, block, text)
                        else:
                            keep_unassigned(block, '未找到可关联的题目')
                            orphan_reference = True
                        continue
                    if section or shared:
                        reference_section = orphan_reference = False
                        pending_blocks=[]
                        range_match=RANGE.search(text)
                        active_group = {'key':f'g{len(groups)+1}', 'title':section or text[:60],
                            'material_text':'', 'asset_keys':[], 'block_ids':[], 'decision':'candidate',
                            'question_keys':[], '_strong':bool(section or RANGE.search(text)),
                            '_text_evidence':'', '_range':tuple(map(int,range_match.groups())) if range_match else None,
                            'warnings':[]}
                        groups.append(active_group)
                        active_question = None
                    if number and not shared:
                        reference_section = orphan_reference = False
                        source_number = next(v for v in number.groups()[:3] if v)
                        explicit_range=active_group.get('_range') if active_group else None
                        if explicit_range and not explicit_range[0]<=int(source_number)<=explicit_range[1]:
                            active_group=None
                        if active_group is None and active_question is None and pending_blocks:
                            # 无显式材料标题的阅读文章/表格仍要保留，归属先作为候选。
                            active_group={'key':f'g{len(groups)+1}','title':'待核对公共材料','material_text':'',
                                'asset_keys':[],'block_ids':[],'decision':'candidate','question_keys':[],
                                '_strong':False,'_implicit':True,'_text_evidence':'','warnings':[]}
                            for pending in pending_blocks:
                                active_group['block_ids'].append(pending['id'])
                                if pending.get('img_path'):
                                    active_group['asset_keys'].append(make_asset(pending))
                                else:
                                    active_group['material_text']+='\n'+pending['_text']
                                    active_group['_text_evidence']+='\n'+pending['_text']
                            groups.append(active_group)
                            pending_blocks=[]
                        # 指令列表不是新题；列表型题号需要作答语义，选项列表走下面分支。
                        stem = number.group(4)
                        active_question = {'key':f'q{len(questions)+1}', 'source_number':source_number,
                            'title':f'第{source_number}题', 'stem':'', 'kind':'choice' if re.search(r'选项|选择|选出|最能|最符合',stem) else 'free_response',
                            'options':[], 'asset_keys':[], 'group_key':active_group['key'] if active_group else None,
                            'source_pages':[page_idx+1], 'source_block_ids':[block['id']],
                            'correct_answer':'', 'explanation':'', 'student_answer':'', 'warnings':[],
                            'option_mode':'text',
                            '_scope':(export_section, source_label),
                            'source_scope':{'export_group':export_section, 'source_label':source_label}}
                        attach_text(active_question, block, stem)
                        questions.append(active_question)
                        if active_group:
                            active_group['question_keys'].append(active_question['key'])
                        continue
                    if kind in {'image','chart','table'} and block.get('img_path'):
                        if orphan_reference or reference_section and active_question is None:
                            keep_unassigned(block, '答案/解析图片缺少唯一的题目归属')
                            unassigned_blocks[-1]['asset_keys'] = [make_asset(block)]
                            continue
                        if active_question:
                            asset_key = make_asset(block)
                            active_question['asset_keys'].append(asset_key)
                            active_question.setdefault('asset_roles', {})[asset_key] = (
                                'explanation' if active_question.get('_field') == 'explanation' else 'question')
                            if active_question.get('_field', 'stem') == 'stem' and _has_image_options(
                                    block, middle['pdf_info'][page_idx], active_question['stem']):
                                active_question['_image_options'] = True
                            active_question['source_pages'] = sorted(set(active_question['source_pages']+[page_idx+1]))
                            active_question['source_block_ids'].append(block['id'])
                        elif active_group:
                            active_group['asset_keys'].append(make_asset(block))
                            active_group['block_ids'].append(block['id'])
                            active_group['_text_evidence'] += '\n'+' '.join(captions)+' '+str(block.get('content',''))
                            active_group['material_text'] += '\n'+' '.join(captions)
                        else:
                            pending_blocks.append(block)
                        continue
                    if not text:
                        continue
                    if orphan_reference:
                        keep_unassigned(block, '上一段答案/解析的归属尚未确定')
                        continue
                    if active_question:
                        if not section:
                            attach_text(active_question, block, text)
                    elif active_group:
                        active_group['material_text'] += '\n'+text
                        active_group['_text_evidence'] += '\n'+text
                        active_group['block_ids'].append(block['id'])
                    else:
                        pending_blocks.append(block)
            # 确定组保留原始证据；无充分范围的组只作为可手动确认/拆分的候选。
            for group in groups:
                group.pop('_range',None)
                count = len(group['question_keys'])
                implicit=group.pop('_implicit',False)
                if implicit and count==1:
                    question=next(q for q in questions if q['key']==group['question_keys'][0])
                    question['stem']=group['material_text'].strip()+'\n\n'+question['stem']
                    question['asset_keys']+=group['asset_keys']
                    question['group_key']=None
                    group['question_keys']=[]
                evidence=group['_text_evidence']+'\n'+group['material_text']
                references=[]
                for question in questions:
                    if question['key'] not in group['question_keys']:
                        continue
                    explicit=bool(re.search(r'上述|材料|文中|作者|表中|资料|案例中',question['stem']))
                    longest=max((m.size for m in SequenceMatcher(None,evidence,question['stem'],autojunk=False).get_matching_blocks()),default=0)
                    references.append(explicit or longest>=6)
                if group.pop('_strong') and (RANGE.search(group['material_text']) or count>=2 and all(references)):
                    group['decision'] = 'suggested'
                else:
                    group['warnings'].append('材料范围或共同引用依据需人工核对，可调整题组归属')
                group.pop('_text_evidence')
                group['material_text'] = group['material_text'].strip()
            groups = [g for g in groups if g['question_keys']]
            valid_groups = {g['key'] for g in groups}
            for question in questions:
                question.pop('_field',None)
                question.pop('_scope',None)
                if question.pop('_image_options', False) and not question['options']:
                    question['kind'] = 'choice'
                    question['option_mode'] = 'image'
                question['asset_keys']=list(dict.fromkeys(question['asset_keys']))
                if question['group_key'] not in valid_groups:
                    question['group_key'] = None
                question['stem'] = question['stem'].strip()
                keys = [o['key'] for o in question['options']]
                if len(keys) != len(set(keys)):
                    question['warnings'].append('选项字母重复，请校对')
                if not question['correct_answer']:
                    question['warnings'].append('原文件未识别到正确答案，录入后待补充')
                if re.search(r'【\s*(?:答案|解析)\s*】|答案与解析', question['stem']):
                    question['warnings'].append('题干中疑似混有答案/解析，请核对内容边界')
                if question['options'] and question['correct_answer']:
                    answer = question['correct_answer']
                    if not re.fullmatch('[A-H]+', answer) or any(key not in keys for key in answer):
                        question['warnings'].append('原文答案与选项不匹配，请核对')
                question['answer_status'] = 'provided' if question['correct_answer'] else 'missing'
            if not questions:
                raise ValueError('没有识别到题目，请核对原文件或题号；原图与解析结果仍保留在任务中')
            if len(questions)>500:
                raise ValueError('题目超过 500 道，请拆分文件导入')
            notices += ['题目、题组和图片需校对确认；本次导入不会增加复习或答错次数。',
                       '图表分析的近似数值和图像摘要不作为原始题干或正确答案，已保留原图。']
            if repaired:
                notices.append('已用原 PDF 字符位置校对文字顺序，扫描图中的文字仍需核对。')
            expected=re.search(r'下载(\d+)题',original_name)
            if expected and int(expected.group(1))!=len(questions):
                notices.append(f'文件名标注 {expected.group(1)} 题，本次识别 {len(questions)} 题，请重点核对是否漏题。')
            return {'schema_version':'pdf-question-draft-v1','filename':original_name,
                'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
                'page_count':len(document.pages),'mineru_version':middle['_version_name'],
                'groups':groups,'questions':questions,'assets':list(assets.values()),'notices':notices,
                'unassigned_blocks':unassigned_blocks}
    finally:
        renderer.close()


def parse_pdf_questions(source: Path, output: Path, original_name: str, cancel_check=None) -> dict:
    if cancel_check is not None:
        cancel_check()
    validate_pdf(source)
    content_list = run_mineru(source, output, cancel_check=cancel_check)
    if cancel_check is not None:
        cancel_check()
    result = structure_pdf(source, content_list, original_name)
    if cancel_check is not None:
        cancel_check()
    _save_structure_diagnostics(output, result)
    return draft_v1_payload(result)
