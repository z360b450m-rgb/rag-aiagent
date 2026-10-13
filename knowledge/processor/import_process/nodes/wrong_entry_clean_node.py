import re
from html.parser import HTMLParser

from knowledge.processor.import_process.base import BaseNode
from knowledge.processor.import_process.state import ImportGraphState
from knowledge.processor.import_process.exceptions import ValidationError


class _EntryHtmlParser(HTMLParser):
    """提取检索文本，保留图片引用、公式内容和段落顺序。"""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.skip_depth = 0

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag in ('script', 'style'):
            self.skip_depth += 1
        if self.skip_depth:
            return
        if tag in ('p', 'div', 'br', 'li', 'tr', 'h1', 'h2', 'h3'):
            self.parts.append('\n')
        if tag in ('td', 'th'):
            self.parts.append('\t')
        if tag == 'img':
            self.parts.append(f"[图片：{attrs.get('alt', '')} 地址：{attrs.get('src', '')}]")
        if attrs.get('data-entry-link'):
            self.parts.append(f"[关联错题：{attrs['data-entry-link']}]")
        if tag == 'span' and attrs.get('data-latex'):
            self.parts.append(f" ${attrs['data-latex']}$ ")

    def handle_endtag(self, tag):
        if tag in ('script', 'style') and self.skip_depth:
            self.skip_depth -= 1
            return
        if not self.skip_depth and tag in ('p', 'div', 'li', 'tr'):
            self.parts.append('\n')

    def handle_data(self, data):
        if not self.skip_depth:
            self.parts.append(data)


class WrongEntryCleanNode(BaseNode):
    """
    WrongEntryCleanNode主要职责：

    1. 获取错题和题组中的原始内容
    2. 提取HTML正文、公式、图片引用和公共材料
    3. 更新cleaned_entries，返回state
    """

    name = 'wrong_entry_clean_node'

    def process(self, state: ImportGraphState) -> ImportGraphState:
        #1.获取校验后的错题和公共材料
        entries = state.get('entries')
        if not isinstance(entries, list) or not entries:
            raise ValidationError('entries为空或者无效', self.name)
        group_map = {group['id']: group for group in state.get('question_groups', [])}

        #2.清洗检索副本，保留原始业务数据
        cleaned_entries = []
        for entry in entries:
            cleaned_entry = dict(entry)
            for field in ('title', 'question', 'wrong_answer', 'correct_answer', 'subject', 'source', 'notebook_name'):
                cleaned_entry[field] = self._clean_html(entry.get(field))
            group = group_map.get(entry.get('group_id'), {})
            cleaned_entry['material'] = self._clean_html(group.get('material'))
            cleaned_entry['material_drawings'] = group.get('drawings')
            if not cleaned_entry['question'] and not entry.get('drawings'):
                raise ValidationError('错题题干为空且没有绘图', self.name)
            cleaned_entries.append(cleaned_entry)

        #3.更新&返回state
        state['cleaned_entries'] = cleaned_entries
        return state

    def _clean_html(self, content):
        #1.校验文本类型
        if content is None:
            return ''
        if not isinstance(content, str):
            raise ValidationError('错题文本字段必须为字符串', self.name)

        #2.提取HTML文本并统一空白字符
        parser = _EntryHtmlParser()
        parser.feed(content)
        parser.close()
        text = ''.join(parser.parts).replace('\r\n', '\n').replace('\r', '\n')
        text = re.sub(r'[^\S\n]+', ' ', text)
        return re.sub(r'\n\s*\n+', '\n\n', text).strip()
