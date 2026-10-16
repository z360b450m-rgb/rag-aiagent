"""Published question-level semantic retrieval with a scoped legacy migration path."""
import json
import re

from knowledge.processor.query_process.base import BaseNode
from knowledge.processor.query_process.state import QueryGraphState
from knowledge.processor.query_process.exceptions import SearchError, StateFieldError
from knowledge.schema.wrong_entry_semantic import AuthorizedScope, RetrievalResult
from knowledge.services.wrong_entry.normalize import normalize_html
from knowledge.services.wrong_entry.config import SemanticConfig
from knowledge.services.wrong_entry.publication import manifest_repository
from knowledge.services.wrong_entry.retrieval import infer_intent
from knowledge.services.wrong_entry.runtime import retrieval_service, candidate_document
from knowledge.utils.bge_m3_embedding_util import get_bge_m3_embedding_model, generate_hybrid_embeddings
from knowledge.utils.milvus_util import get_milvus_client, create_hybrid_search_requests, execute_hybrid_search_query


class WrongEntrySearchNode(BaseNode):
    name = 'wrong_entry_search_node'

    def process(self, state: QueryGraphState) -> QueryGraphState:
        user_id = state.get('user_id')
        query = state.get('rewritten_query') or state.get('original_query')
        if not isinstance(user_id, str) or not user_id.strip():
            raise StateFieldError(node_name=self.name, field_name='user_id', expected_type=str)
        if not isinstance(query, str) or not query.strip():
            raise StateFieldError(node_name=self.name, field_name='original_query', expected_type=str)
        question = state.get('current_question') or {}
        entry_id = str(question.get('id') or question.get('entry_id') or '')
        intent = infer_intent(state.get('original_query') or query, state.get('request_plan'), bool(entry_id))
        state['retrieval_intent'] = intent
        scope = AuthorizedScope(tenant_id=user_id, kb_ids=state.get('kb_ids') or [],
                                notebook_ids=state.get('notebook_ids') or [])
        manifest = manifest_repository()
        managed = manifest.managed(scope)
        client = get_milvus_client()
        if client is None:
            raise SearchError('Milvus不可用', node_name=self.name)
        if not managed and not manifest.has_history():
            semantic_collection = SemanticConfig.from_env().collection
            if client.has_collection(collection_name=semantic_collection):
                description = client.describe_collection(collection_name=semantic_collection)
                if description.get('collection_name') == semantic_collection:
                    raise SearchError('远端已有语义索引，但本地发布清单为空。请恢复匹配的清单备份后检索。', node_name=self.name)
        semantic = None
        if managed:
            semantic = retrieval_service(manifest, client).search(scope, query, entry_id, intent)
        legacy_allowed = intent in ('explain', 'related', 'same_type')
        if not legacy_allowed:
            semantic = semantic or RetrievalResult(intent=intent,
                warnings=['此检索需要先为源题建立语义索引及相应证据。'])
            return self._finish(state, semantic, [], scope, manifest)
        if not client.has_collection(collection_name=self.config.wrong_entries_collection):
            return self._finish(state, semantic or RetrievalResult(intent=intent), [], scope, manifest)
        base = f'user_id == {json.dumps(user_id, ensure_ascii=False)} and source_type == "wrong_entry"'
        for field, values in [('kb_id', scope.kb_ids), ('notebook_id', scope.notebook_ids)]:
            if values:
                base += f' and {field} in {json.dumps(values, ensure_ascii=False)}'
        revoked = manifest.revoked_ids(user_id)
        if revoked:
            base += ' and kb_id not in ' + json.dumps(revoked)
        # Use the source task itself for "find similar", not just the words "find similar".
        embedding_query = query
        if entry_id and intent != 'explain':
            source = next((r['snapshot'] for r in manifest.active(scope) if r['entry_id'] == entry_id), None)
            if source:
                embedding_query = source.stem
            elif not any(r['entry_id'] == entry_id for r in managed):
                source_rows = client.query(collection_name=self.config.wrong_entries_collection,
                    filter=base + f' and entry_id == {json.dumps(entry_id)}', limit=1, output_fields=['content'])
                if source_rows:
                    text, _, _ = normalize_html(source_rows[0]['content'])
                    text = text.split('题干：', 1)[-1]
                    embedding_query = re.split(r'学生错误答案：|正确答案：', text)[0]
        expression = base
        if entry_id:
            operator = '==' if intent == 'explain' else '!='
            expression += f' and entry_id {operator} {json.dumps(entry_id, ensure_ascii=False)}'
        for row in managed:
            suppressed = ' and '.join(f'{key} == {json.dumps(value)}' for key, value in {
                'kb_id': row['kb'], 'notebook_id': row['book'], 'entry_id': row['entry_id']}.items())
            expression += f' and not ({suppressed})'
        model = get_bge_m3_embedding_model()
        if model is None:
            raise SearchError('错题检索模型不可用', node_name=self.name)
        vectors = generate_hybrid_embeddings(model, embedding_documents=[embedding_query])
        if not vectors:
            raise SearchError('错题检索向量生成失败', node_name=self.name)
        requests = create_hybrid_search_requests(dense_vector=vectors['dense'][0], sparse_vector=vectors['sparse'][0],
            dense_params={'metric_type': 'COSINE'}, sparse_params={'metric_type': 'IP'}, expr=expression, limit=50)
        results = execute_hybrid_search_query(milvus_client=client,
            collection_name=self.config.wrong_entries_collection, search_requests=requests,
            ranker_weights=(0.5, 0.5), limit=50,
            output_fields=['chunk_id', 'content', 'item_name', 'user_id', 'entry_id',
                           'notebook_id', 'kb_id', 'group_id', 'source_type', 'title', 'part'])
        if results is None:
            if semantic is None:
                raise SearchError('错题旧索引查询失败', node_name=self.name)
            semantic.warnings.append('旧索引不可用，仅返回已发布语义索引候选。')
            results = [[]]
        legacy = results[0] if results else []
        if semantic is None:
            state.update(embedding_chunks=legacy, semantic_retrieval=False)
            return state
        return self._finish(state, semantic, legacy, scope, manifest)

    @staticmethod
    def _finish(state, semantic, legacy, scope, manifest):
        # Recheck after remote calls so tombstones created during retrieval remain effective.
        current = {r['active_generation'] for r in manifest.active(scope)}
        semantic.candidates = [c for c in semantic.candidates if c.generation in current]
        docs = [candidate_document(c, semantic.intent) for c in semantic.candidates]
        managed = {(r['kb'], r['book'], r['entry_id']) for r in manifest.managed(scope)}
        revoked = set(manifest.revoked_ids(scope.tenant_id))
        seen = {d['entry_id'] for d in docs}
        for hit in legacy:
            entity = hit.get('entity') or {}
            membership = (entity.get('kb_id', ''), entity.get('notebook_id', ''), entity.get('entry_id'))
            if (not entity.get('entry_id') or entity['entry_id'] in seen or membership in managed
                    or entity.get('kb_id', '') in revoked
                    or not scope.permits(entity.get('user_id'), entity.get('kb_id', ''), entity.get('notebook_id', ''))):
                continue
            text, _, _ = normalize_html(entity.get('content') or '')
            if semantic.intent != 'explain':
                text = re.split(r'学生错误答案：|正确答案：', text)[0]
            docs.append({**entity, 'content': text, 'source': 'legacy_candidate'})
            seen.add(entity['entry_id'])
        state.update(semantic_retrieval=True, question_candidates=[c.model_dump() for c in semantic.candidates],
            relation_findings=[f.model_dump() for c in semantic.candidates for f in c.findings],
            retrieval_warnings=semantic.warnings, reranked_docs=docs[:10], embedding_chunks=[])
        if not docs:
            state['answer'] = '没有检索到满足当前条件且证据足够的题目。' + (
                '\n' + '\n'.join(semantic.warnings) if semantic.warnings else '')
        return state
