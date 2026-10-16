"""Convert learning PDFs to Markdown, preserving local MinerU image assets."""
import base64
import hashlib
from pathlib import Path
import re

from knowledge.services.pdf_question_import import run_mineru, validate_pdf


def parse_pdf_document(source: Path, output: Path) -> dict:
    page_count = validate_pdf(source)
    content_list = run_mineru(source, output)
    markdown = content_list.with_name(source.stem + '.md')
    if not markdown.is_file():
        raise ValueError('PDF 解析未生成 Markdown，请检查解析服务')
    content = markdown.read_text(encoding='utf-8')
    if not content.strip():
        raise ValueError('PDF 未识别到学习资料内容')
    assets = {}
    total_bytes = 0

    def image_reference(reference):
        nonlocal total_bytes
        root = markdown.parent.resolve()
        path = (root / reference).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError('PDF 解析图片缺失或路径无效')
        data = path.read_bytes()
        if data.startswith(b'\xff\xd8\xff'):
            mime = 'image/jpeg'
        elif data.startswith(b'\x89PNG\r\n\x1a\n'):
            mime = 'image/png'
        else:
            raise ValueError('PDF 解析图片格式不支持')
        digest = hashlib.sha256(data).hexdigest()
        key = 'asset-' + digest[:24]
        if key not in assets:
            total_bytes += len(data)
            if total_bytes > 100 * 1024 * 1024:
                raise ValueError('PDF 解析图片总大小超过 100 MB，请拆分文件')
            assets[key] = dict(key=key, sha256=digest, mime=mime,
                               content_base64=base64.b64encode(data).decode())
        return 'knowledge-asset:' + key

    # MinerU emits inline Markdown images and occasionally HTML image tags.
    content = re.sub(r'(!\[[^\]]*\]\()([^\s)]+)(\))',
                     lambda m: m[1] + image_reference(m[2].strip('<>')) + m[3], content)
    content = re.sub(r'(<img\b[^>]*?\bsrc=["\'])([^"\']+)(["\'])',
                     lambda m: m[1] + image_reference(m[2]) + m[3], content, flags=re.I)
    return dict(content=content, page_count=page_count, assets=list(assets.values()))
