from langchain_text_splitters import RecursiveCharacterTextSplitter

from knowledge.processor.import_process.base import BaseNode
from knowledge.processor.import_process.state import ImportGraphState
from knowledge.processor.import_process.exceptions import ValidationError


class WrongEntrySplitNode(BaseNode):
    """
    WrongEntrySplitNode主要职责：

    1. 获取清洗后的错题和切分配置
    2. 组装题干、公共材料和答案，切分超长文本
    3. 保存题目归属和切片元数据，更新chunks并返回state
    """

    name = 'wrong_entry_split_node'

    def process(self, state: ImportGraphState) -> ImportGraphState:
        #1.获取清洗后的错题和切分配置
        entries = state.get('cleaned_entries')
        if not isinstance(entries, list) or not entries:
            raise ValidationError('cleaned_entries为空或者无效', self.name)
        max_length = self.config.max_content_length
        if max_length < 1:
            raise ValidationError('max_content_length必须大于零', self.name)
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=max_length,
            chunk_overlap=min(100, max_length // 10),
            separators=['\n\n', '\n', '。', ' ', ''],
        )

        #2.逐题组装，保留公共材料和不同答案的语义
        chunks = []
        for entry in entries:
            title = entry.get('title') or '未命名错题'
            subject = entry.get('subject') or '未分类'
            sections = [f'题目：{title}', f'学科：{subject}']
            if entry.get('notebook_name'):
                sections.append(f"错题本：{entry['notebook_name']}")
            if entry.get('tags'):
                sections.append('标签：' + '、'.join(str(tag) for tag in entry['tags']))
            for field, label in (
                ('material', '公共材料'), ('question', '题干'),
                ('wrong_answer', '学生错误答案'), ('correct_answer', '正确答案'),
            ):
                if entry.get(field):
                    sections.append(f"{label}：\n{entry[field]}")
            if entry.get('drawings') or entry.get('material_drawings'):
                sections.append('附有绘图，需通过原题查看。')
            contents = splitter.split_text('\n\n'.join(sections))

            #3.组装与原有向量节点兼容的chunk及业务元数据
            for index, content in enumerate(contents):
                chunks.append({
                    'title': title,
                    'file_title': title,
                    'parent_title': entry.get('group_id') or '',
                    'content': content,
                    'item_name': subject,  # 兼容原有向量节点字段，不执行商品识别
                    'source_type': 'wrong_entry',
                    'kb_id': state.get('kb_id', ''),
                    'content_hash': entry.get('content_hash', ''),
                    'user_id': state['user_id'],
                    'entry_id': entry['id'],
                    'notebook_id': entry['notebook_id'],
                    'group_id': entry.get('group_id') or '',
                    'sub_question_order': entry.get('sub_question_order'),
                    'subject': subject,
                    'source': entry.get('source') or '',
                    'updated_at': entry.get('updated_at'),
                    'part': index + 1,
                })

        #4.更新&返回state
        state['chunks'] = chunks
        return state
