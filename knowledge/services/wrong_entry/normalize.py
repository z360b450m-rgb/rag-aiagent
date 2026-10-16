"""Loss-aware HTML normalization. Asset URLs and business IDs never become embedding text."""
from html.parser import HTMLParser
import re

from knowledge.schema.wrong_entry_semantic import MaterialSnapshot, QuestionSnapshot, stable_key


class _TextParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts, self.assets, self.links = [], [], []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag in ('script', 'style'):
            self.skip += 1
        if self.skip:
            return
        if tag in ('p', 'div', 'br', 'li', 'tr', 'h1', 'h2', 'h3'):
            self.parts.append('\n')
        if tag == 'table':
            self.parts.append('\n[表格开始]\n')
        if tag in ('td', 'th'):
            self.parts.append('\t')
        if tag == 'img':
            if attrs.get('src'):
                self.assets.append(attrs['src'])
            self.parts.append('[题图：尚未核实视觉内容]')
        if attrs.get('data-entry-link'):
            self.links.append(attrs['data-entry-link'])
        if attrs.get('data-latex'):
            self.parts.append(' $' + attrs['data-latex'] + '$ ')

    def handle_endtag(self, tag):
        if tag in ('script', 'style') and self.skip:
            self.skip -= 1
        if not self.skip and tag in ('p', 'div', 'li', 'tr'):
            self.parts.append('\n')
        if not self.skip and tag == 'table':
            self.parts.append('\n[表格结束]\n')

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def normalize_html(value):
    if value is None:
        value = ''
    if not isinstance(value, str):
        raise ValueError('Question text must be a string')
    parser = _TextParser()
    parser.feed(value)
    parser.close()
    text = ''.join(parser.parts)
    # Also accept legacy plain-text image markers without embedding signed addresses.
    def image(match):
        parser.assets.append(match[1])
        return '[题图：尚未核实视觉内容]'
    text = re.sub(r'\[图片：[^\]\n]*?地址：([^\]\s]+)\]', image, text)
    def entry_link(match):
        parser.links.append(match[1])
        return '[关联题]'
    text = re.sub(r'\[关联错题：([^\]]+)\]', entry_link, text)
    text = re.sub(r'https?://[^\s<>\]]+', '[链接]', text)
    text = re.sub(r'[^\S\n\t]+', ' ', text)
    text = re.sub(r'\n[ \t]*\n+', '\n\n', text).strip()
    return text, list(dict.fromkeys(parser.assets)), list(dict.fromkeys(parser.links))


def normalize_entries(tenant_id, kb_id, entries, groups):
    group_map = {g['id']: g for g in groups}
    snapshots = []
    for entry in entries:
        if entry.get('user_id') != tenant_id or not entry.get('id') or not entry.get('notebook_id'):
            raise ValueError('Invalid question ownership')
        full_stem, assets, links = normalize_html(entry.get('question'))
        if not full_stem and not entry.get('drawings'):
            raise ValueError('Empty question')
        # Retain options as atomic units; do not split an option into a different parent question.
        parts = re.split(r'(?m)^\s*(?=[A-H][.．、]\s*)', full_stem)
        stem = parts[0].strip()
        options = [x.strip() for x in parts[1:] if x.strip()]
        if not stem:
            stem, options = full_stem, []
        reference, _, _ = normalize_html(entry.get('correct_answer'))
        observed, _, _ = normalize_html(entry.get('wrong_answer'))
        material = None
        group_id = entry.get('group_id')
        if group_id:
            group = group_map.get(group_id)
            if not group or group.get('notebook_id') != entry['notebook_id'] or group.get('user_id', tenant_id) != tenant_id:
                raise ValueError('Missing or unauthorized material')
            text, images, _ = normalize_html(group.get('material'))
            if group.get('drawings'):
                images.append('drawing:' + stable_key(group['drawings']))
            material = MaterialSnapshot(material_key=stable_key(tenant_id, kb_id, entry['notebook_id'], group_id),
                group_id=group_id, text=text, asset_refs=images,
                visual_status='unverified' if images else 'not_required',
                source_updated_at=int(group.get('updated_at') or 0),
                content_hash=stable_key(text, images, group.get('drawings')))
        if entry.get('drawings'):
            assets.append('drawing:' + stable_key(entry['drawings']))
        subject, _, _ = normalize_html(entry.get('subject'))
        title, _, _ = normalize_html(entry.get('title'))
        kind = entry.get('question_kind', 'unknown')
        if entry.get('source') == '设计展示示例':
            kind = 'demo'
        content_hash = stable_key(stem, options, assets, reference, observed,
            material.content_hash if material else '', entry.get('tags', []), subject, title, kind, links)
        snapshots.append(QuestionSnapshot(question_key=stable_key(tenant_id, entry['id']), tenant_id=tenant_id,
            entry_id=entry['id'], kb_id=kb_id, notebook_id=entry['notebook_id'], title=title,
            subject=subject, stem=stem, options=options, material=material, asset_refs=assets,
            user_links=links, reference_text=reference, observed_answer=observed,
            question_kind=kind, tags=[str(x) for x in (entry.get('tags') or [])],
            source=str(entry.get('source') or ''), source_updated_at=int(entry.get('updated_at') or 0),
            content_hash=content_hash))
    return snapshots
