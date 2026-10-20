"""查询流程主图

使用 LangGraph 构建知识库查询工作流。
"""

from functools import lru_cache
from typing import TypedDict

from langgraph.graph import StateGraph, END
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from knowledge.core.env import load_project_env
from knowledge.processor.query_process.state import QueryGraphState, create_default_state
from knowledge.processor.query_process.node.answer_output_node import AnswerOutputNode
from knowledge.processor.query_process.node.item_name_confirm_node import ItemNameConfirmNode
from knowledge.processor.query_process.node.vector_search_node import VectorSearchNode
from knowledge.processor.query_process.node.hybd_search_node import HyDeSearchNode
from knowledge.processor.query_process.node.mcp_search_node import McpSearchNode
from knowledge.processor.query_process.node.kg_search_node import KnowledgeGraphSearchNode
from knowledge.processor.query_process.node.rrf_node import RrfNode
from knowledge.processor.query_process.node.rerank_node import RerankNode
from knowledge.processor.query_process.node.history_load_node import HistoryLoadNode
from knowledge.processor.query_process.node.history_compress_node import HistoryCompressNode
from knowledge.processor.query_process.node.request_parse_node import RequestParseNode
from knowledge.processor.query_process.node.scope_resolve_node import ScopeResolveNode
from knowledge.processor.query_process.node.clarification_node import ClarificationNode
from knowledge.processor.query_process.node.dispatch_node import DispatchNode
from knowledge.processor.query_process.node.chat_node import ChatNode
from knowledge.processor.query_process.node.llm_node import LLMNode
from knowledge.processor.query_process.node.stats_node import StatsNode
from knowledge.processor.query_process.node.review_plan_node import ReviewPlanNode
from knowledge.processor.query_process.node.retrieval_router_node import RetrievalRouterNode
from knowledge.processor.query_process.node.wrong_entry_search_node import WrongEntrySearchNode
from knowledge.processor.query_process.node.knowledge_learn_node import KnowledgeLearnNode

# 加载环境变量
load_project_env()


class QueryRuntimeContext(TypedDict):
    stats_access_token: str


def _checkpoint_node(node):
    """凭据仅在节点执行期间注入，不进入图输入、检查点或中间写入。"""
    def run(state: QueryGraphState, runtime: Runtime[QueryRuntimeContext]):
        local_state = dict(state)
        local_state['stats_access_token'] = (runtime.context or {}).get('stats_access_token', '')
        result = node(local_state)
        result.pop('stats_access_token', None)
        return result
    return run


def route_after_item_confirm(state: QueryGraphState) -> bool:
    """学习主题确认后的路由逻辑。

    根据是否已有答案决定是否跳过搜索直接输出。

    Args:
        state: 查询图状态。

    Returns:
        True 表示已有答案需要跳过搜索，False 表示继续搜索流程。
    """
    if state.get("answer"):
        return True
    return False


def _search_updates(node, *fields):
    """并行分支只提交自己的结果，避免重复写入会话等共享状态。"""
    def run(state):
        result = node(dict(state))
        return {field: result[field] for field in fields if field in result}
    return run


def route_after_dispatch(state: QueryGraphState) -> str:
    """采用已校验的统一分流结果。"""
    #1.获取统一分流结果
    route = state.get('route')
    #2.校验允许的业务路径
    if route not in ('chat', 'rag', 'stats', 'review', 'clarify'):
        raise ValueError('统一分流没有返回有效路线')
    #3.返回下一个业务分支
    return route


def route_after_retrieval(state: QueryGraphState) -> str:
    """个人错题和教学资料分别检索；已有提示直接输出。"""
    #1.已有澄清或范围提示时，进入统一输出
    if state.get('answer'):
        return 'answer_output'
    #2.使用已确认的范围进入错题检索
    if state.get('search_scope') == 'wrong_entry':
        return 'wrong_entry_search'
    if (state.get('request_plan') or {}).get('action') == 'learn' or state.get('kb_ids'):
        return 'knowledge_learn'
    #3.资料检索先确认学习主题
    return 'item_name_confirm'


def create_query_graph(checkpointer=None) -> CompiledStateGraph:
    """读取历史与任务范围→请求解析→范围校验→统一分流→业务节点→统一输出。

    RAG资料线：主题确认→四路并行搜索→RRF→精排。
    RAG错题线：用户隔离的错题搜索→RRF→精排。
    """
    #1.定义LangGraph工作流
    workflow = StateGraph(QueryGraphState, context_schema=QueryRuntimeContext)

    #2.实例化节点，沿用现有节点名称和结果字段
    nodes = {
        'history_load': HistoryLoadNode(),
        'history_compress': HistoryCompressNode(),
        'request_parse': RequestParseNode(),
        'scope_resolve': ScopeResolveNode(),
        'clarification': ClarificationNode(),
        'dispatch': DispatchNode(),
        'chat': ChatNode(),
        'llm': LLMNode(),
        'stats': StatsNode(),
        'review': ReviewPlanNode(),
        'retrieval_router': RetrievalRouterNode(),
        'wrong_entry_search': WrongEntrySearchNode(),
        'knowledge_learn': KnowledgeLearnNode(),
        'item_name_confirm': ItemNameConfirmNode(),
        'multi_search': lambda state: {},
        'search_embedding': _search_updates(VectorSearchNode(), 'embedding_chunks'),
        'search_embedding_hyde': _search_updates(HyDeSearchNode(), 'hyde_embedding_chunks'),
        'query_kg': _search_updates(KnowledgeGraphSearchNode(), 'kg_chunks', 'kg_triples'),
        'web_search_mcp': _search_updates(McpSearchNode(), 'web_search_docs'),
        'join': lambda state: {},
        'rrf': RrfNode(),
        'rerank': RerankNode(),
        'answer_output': AnswerOutputNode(),
    }
    for name, node in nodes.items():
        workflow.add_node(name, _checkpoint_node(node) if checkpointer is not None else node)

    #3.统一读取上下文后进行意图分流
    workflow.set_entry_point('history_load')
    workflow.add_edge('history_load', 'history_compress')
    workflow.add_edge('history_compress', 'request_parse')
    workflow.add_edge('request_parse', 'scope_resolve')
    workflow.add_edge('scope_resolve', 'clarification')
    workflow.add_edge('clarification', 'dispatch')
    workflow.add_conditional_edges('dispatch', route_after_dispatch, {
        'chat': 'chat', 'rag': 'retrieval_router', 'stats': 'stats', 'review': 'review', 'clarify': 'answer_output',
    })
    workflow.add_edge('chat', 'llm')
    workflow.add_edge('llm', 'answer_output')
    workflow.add_conditional_edges('stats', route_after_item_confirm, {
        True: 'answer_output', False: 'llm',
    })
    workflow.add_conditional_edges('review', route_after_item_confirm, {
        True: 'answer_output', False: 'llm',
    })

    #4.RAG分流：教学资料和个人错题使用不同检索入口
    workflow.add_conditional_edges('retrieval_router', route_after_retrieval, {
        'answer_output': 'answer_output',
        'wrong_entry_search': 'wrong_entry_search',
        'knowledge_learn': 'knowledge_learn',
        'item_name_confirm': 'item_name_confirm',
    })
    workflow.add_conditional_edges('item_name_confirm', route_after_item_confirm, {
        False: 'multi_search', True: 'answer_output',
    })
    workflow.add_conditional_edges('wrong_entry_search',
        lambda state: 'answer_output' if state.get('semantic_retrieval') else 'rrf',
        {'answer_output': 'answer_output', 'rrf': 'rrf'})
    workflow.add_conditional_edges('knowledge_learn', route_after_item_confirm, {
        True: 'answer_output', False: 'multi_search',
    })

    #5.资料四路搜索并行执行，只提交各自的检索结果
    search_nodes = ['search_embedding', 'search_embedding_hyde', 'query_kg', 'web_search_mcp']
    for name in search_nodes:
        workflow.add_edge('multi_search', name)
    workflow.add_edge(search_nodes, 'join')

    #6.融合和精排后统一生成答案、保存历史并结束响应
    workflow.add_edge('join', 'rrf')
    workflow.add_edge('rrf', 'rerank')
    workflow.add_edge('rerank', 'answer_output')
    workflow.add_edge('answer_output', END)
    return workflow.compile(checkpointer=checkpointer)


# 创建全局图实例
query_app = create_query_graph()


@lru_cache(maxsize=1)
def get_checkpoint_query_app() -> CompiledStateGraph:
    """服务入口使用持久化检查点；独立节点/图测试无需连接数据库。"""
    from knowledge.utils.query_checkpoint_util import get_query_checkpointer

    return create_query_graph(checkpointer=get_query_checkpointer())









# -----------------------------------------
# 测试
# -----------------------------------------
def test_run_query(
        query: str,
        session_id: str = "",
        item_names: list = None,
        is_stream: bool = False,
        user_id: str = '',
        current_question=None,
        search_scope: str = '',
) -> dict:
    """便捷函数：运行查询流程。

    Args:
        query: 用户查询文本。
        session_id: 会话 ID。
        item_names: 已知的商品名称列表。
        is_stream: 是否启用流式输出。

    Returns:
        最终状态字典。
    """
    import uuid

    initial_state = create_default_state(
        session_id=session_id or "default",
        task_id=str(uuid.uuid4()),
        original_query=query,
        item_names=item_names or [],
        is_stream=is_stream,
        user_id=user_id,
        current_question=current_question,
        search_scope=search_scope,
    )

    return query_app.invoke(initial_state)


if __name__ == "__main__":
    import json
    import uuid
    from knowledge.processor.query_process.base import setup_logging

    setup_logging()
    # ---- 测试场景 1：商品名明确，走完整 pipeline ----
    query = "RS PRO RS-12 数字万用表如何测量电阻？"
    session_id = f"test-{uuid.uuid4()}"
    print(f"测试问题：{query}")
    print(f"会话 ID：{session_id}")

    result = test_run_query(
        query=query,
        session_id=session_id,
        is_stream=False,
    )
    print("\n识别的商品：", json.dumps(result.get("item_names", []), ensure_ascii=False))
    print("改写的问题：", result.get("rewritten_query", ""))
    print("\n最终答案：\n", result.get("answer", ""))

    # ---- 测试场景 2：商品名模糊，被拦截 ----
    # 上游保留的可选测试示例，需要验证拦截分支时再取消注释。
    # print("-" * 60)
    #
    # mock_state_2 = {
    #     "original_query": "万用表怎么测电压？",
    #     "session_id": "test_session_main_graph",
    #     "task_id": "test_task_002",
    #     "is_stream": False,
    # }
    # print(f"  查询: {mock_state_2['original_query']}")
    # result_2 = query_app.invoke(mock_state_2)
    # print(f"\n  【结果】:")
    # print(f"  商品名: {result_2.get('item_names')}")
    # answer_2 = result_2.get("answer", "")
    # print(f"  答案: {answer_2}")
    # print("\n" + "=" * 60)
    # print("全部测试完成")
