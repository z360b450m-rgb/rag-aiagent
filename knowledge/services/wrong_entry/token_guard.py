"""Token-counted semantic segmentation with no encoder-side silent truncation."""
import re

from knowledge.schema.wrong_entry_semantic import SemanticView, stable_key


class TokenBudgetExceeded(ValueError):
    pass


class TokenGuard:
    def __init__(self, tokenizer, limit=512):
        self.tokenizer, self.limit = tokenizer, limit

    def count(self, text):
        return len(self.tokenizer.encode(text, add_special_tokens=True, truncation=False))

    def _atoms(self, text):
        # Protect multiline formulas before considering line/sentence boundaries.
        protected = (r'(\[表格开始\][\s\S]*?\[表格结束\]|'
                     r'(?m:^[ \t]*[A-H][.．、][\s\S]*?(?=^[ \t]*[A-H][.．、]|\Z))|'
                     r'\$\$[\s\S]*?\$\$|\$[^$]*?\$|\\\[[\s\S]*?\\\])')
        for piece in re.split(protected, text):
            if piece.startswith(('$', '\\[', '[表格开始]')) or re.match(r'^[ \t]*[A-H][.．、]', piece):
                yield piece
                continue
            for line in piece.splitlines(keepends=True):
                if re.match(r'^\s*[A-H][.．、]', line) or '\t' in line:
                    yield line
                else:
                    yield from (x for x in re.split(r'(?<=[。！？；;!?])', line) if x)

    def prepare(self, question, drafts, generation, revision, embedding_version):
        views = []
        for draft in drafts:
            anchor = f'视图：{draft.view_type}；任务：{question.structure.family}；动作：{question.structure.action}\n'
            if self.count(anchor) >= self.limit:
                raise TokenBudgetExceeded('Task anchor exceeds encoding limit')
            segments, current = [], ''
            for atom in self._atoms(draft.content):
                if self.count(anchor + atom) > self.limit:
                    raise TokenBudgetExceeded('An indivisible option, table row, formula, or sentence exceeds the token budget')
                if current and self.count(anchor + current + atom) > self.limit:
                    segments.append(anchor + current)
                    current = ''
                current += atom
            if current:
                segments.append(anchor + current)
            for i, content in enumerate(segments):
                data = draft.model_dump()
                data['content'] = content
                views.append(SemanticView(**data, index_item_id=stable_key(question.projection_key, generation,
                    draft.view_type, draft.owner_key, draft.facet_id, i, embedding_version),
                    question_key=question.question_key, tenant_id=question.tenant_id, kb_id=question.kb_id,
                    notebook_id=question.notebook_id, entry_id=question.entry_id, generation=generation,
                    source_revision=revision, segment_no=i, segment_count=len(segments),
                    token_count=self.count(content), encoding_limit=self.limit, embedding_version=embedding_version))
        if not any(v.view_type == 'stem' for v in views):
            raise ValueError('A question must have a non-empty stem view')
        return views
