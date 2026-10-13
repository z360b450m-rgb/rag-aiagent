import json

from knowledge.processor.query_process.base import BaseNode
from knowledge.processor.query_process.state import QueryGraphState
from knowledge.processor.query_process.exceptions import SearchError, StateFieldError
from knowledge.utils.bge_m3_embedding_util import get_bge_m3_embedding_model, generate_hybrid_embeddings
from knowledge.utils.milvus_util import get_milvus_client, create_hybrid_search_requests, execute_hybrid_search_query


class WrongEntrySearchNode(BaseNode):
    """
    WrongEntrySearchNode主要职责：

    1. 获取用户身份和检索问题，生成稠密、稀疏向量
    2. 按用户、知识库、错题本和题目构造过滤条件
    3. 查询错题向量集合，更新embedding_chunks并返回state
    """

    name = 'wrong_entry_search_node'

    def process(self, state: QueryGraphState) -> QueryGraphState:
        #1.获取&校验用户身份和检索问题
        user_id = state.get('user_id')
        query = state.get('rewritten_query') or state.get('original_query')
        if not isinstance(user_id, str) or not user_id.strip():
            raise StateFieldError(node_name=self.name, field_name='user_id', expected_type=str)
        if not isinstance(query, str) or not query.strip():
            raise StateFieldError(node_name=self.name, field_name='original_query', expected_type=str)

        #2.获取模型&向量化检索问题
        model = get_bge_m3_embedding_model()
        client = get_milvus_client()
        if model is None or client is None:
            raise SearchError('错题检索模型或Milvus不可用', node_name=self.name)
        vectors = generate_hybrid_embeddings(model, embedding_documents=[query])
        if not vectors:
            raise SearchError('错题检索向量生成失败', node_name=self.name)

        #3.组装查询过滤条件
        #3.1限定当前用户和错题数据来源
        expression = f'user_id == {json.dumps(user_id, ensure_ascii=False)} and source_type == "wrong_entry"'
        #3.2限定已确认的知识库范围
        if state.get('kb_ids'):
            expression += f" and kb_id in {json.dumps(state['kb_ids'], ensure_ascii=False)}"
        #3.3限定已确认的错题本范围
        if state.get('notebook_ids'):
            expression += f" and notebook_id in {json.dumps(state['notebook_ids'], ensure_ascii=False)}"
        #3.4有当前题目时，只检索该题的切片
        question = state.get('current_question') or {}
        entry_id = question.get('id')
        if entry_id:
            expression += f' and entry_id == {json.dumps(str(entry_id), ensure_ascii=False)}'
        #3.5组装稠密&稀疏混合检索请求
        requests = create_hybrid_search_requests(
            dense_vector=vectors['dense'][0], sparse_vector=vectors['sparse'][0],
            dense_params={'metric_type': 'COSINE'}, sparse_params={'metric_type': 'IP'},
            expr=expression, limit=5,
        )

        #4.执行混合检索&获取错题切片
        results = execute_hybrid_search_query(
            milvus_client=client, collection_name=self.config.wrong_entries_collection,
            search_requests=requests, ranker_weights=(0.5, 0.5),
            output_fields=['chunk_id', 'content', 'item_name', 'user_id', 'entry_id',
                           'notebook_id', 'group_id', 'source_type', 'title', 'part'],
        )
        if results is None:
            raise SearchError('错题索引查询失败', node_name=self.name)

        #5.更新&返回state
        #结果放入embedding_chunks，交给RRF和精排节点处理
        state['embedding_chunks'] = results[0] if results else []
        return state
