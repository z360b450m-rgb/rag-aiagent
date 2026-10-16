"""Resolve persisted library scopes before the existing vector/HyDE/graph retrieval nodes."""
from knowledge.processor.query_process.base import BaseNode
from knowledge.services.document_library_service import list_libraries
from knowledge.utils.bge_m3_embedding_util import get_bge_m3_embedding_model


class KnowledgeLearnNode(BaseNode):
    name = 'knowledge_learn_node'

    def process(self, state):
        owner = state.get('user_id')
        if not owner:
            state['answer'] = '检索知识库资料需要登录，请先登录。'
            return state
        selected = state.get('kb_ids') or []
        rows = list_libraries(owner, selected or None, ready_only=True)
        if not rows or (selected and {row['id'] for row in rows} != set(selected)):
            state['answer'] = '所选知识库尚无可检索的资料，或资料还未入库完成。请在知识库管理中查看处理状态。'
            return state
        state['kb_ids'] = [row['id'] for row in rows]
        state['item_names'] = [row['item_name'] for row in rows]
        state['knowledge_library_names'] = {row['item_name']: row['name'] for row in rows}
        # 在进入并行分支前完成模型加载，沿用原主题确认节点的预加载顺序。
        get_bge_m3_embedding_model()
        state['task_context'] = {**(state.get('task_context') or {}), 'target': 'document',
            'kb_ids': state['kb_ids'], 'notebook_ids': [], 'current_question': None}
        return state
