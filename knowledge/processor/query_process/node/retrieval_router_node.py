from knowledge.processor.query_process.base import BaseNode
from knowledge.processor.query_process.state import QueryGraphState
from knowledge.processor.query_process.exceptions import StateFieldError


class RetrievalRouterNode(BaseNode):
    """
    RetrievalRouterNode主要职责：

    1. 获取统一分流节点确定的检索范围
    2. 校验范围和个人错题查询身份
    3. 更新检索问题，返回state
    """

    name = 'retrieval_router_node'

    def process(self, state: QueryGraphState) -> QueryGraphState:
        #1.获取&校验检索范围
        #检索范围由DispatchNode确定，这里不重新分类
        scope = state.get('search_scope') or ''
        if scope not in ('document', 'wrong_entry'):
            raise StateFieldError(
                node_name=self.name, field_name='search_scope', expected_type=str,
                message='search_scope只支持document或wrong_entry',
            )

        #2.校验个人错题查询的用户身份
        if scope == 'wrong_entry' and not state.get('user_id'):
            state['answer'] = '查询个人错题需要登录，并由错题系统后端传入已校验的用户身份。'

        #3.更新&返回state
        state['search_scope'] = scope
        state['rewritten_query'] = state.get('rewritten_query') or state['original_query']
        return state
