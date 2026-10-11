"""查询流程主图

使用 LangGraph 构建知识库查询工作流。
"""

from langgraph.graph import StateGraph, END
from langgraph.graph.state import CompiledStateGraph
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

# 加载环境变量
load_project_env()


def route_after_item_confirm(state: QueryGraphState) -> bool:
    """商品名称确认后的路由逻辑。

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


def create_query_graph() -> CompiledStateGraph:
    """创建查询流程图。

    Returns:
        编译后的 StateGraph 实例。

    流程结构::

        item_name_confirm
              │
              ├── (有答案) ────────────────────────────> answer_output
              │                                              │
              └── (无答案) ──> multi_search ─────┬──────────>│
                                   │             │           │
                         ┌─────────┼─────────────┼───────┐   │
                         │         │             │       │   │
                         v         v             v       v   │
                   embedding  hyde_embedding  query_kg  web  │
                         │         │             │       │   │
                         └─────────┴─────────────┴───────┘   │
                                       │                     │
                                       v                     │
                                     join                    │
                                       │                     │
                                       v                     │
                                      rrf                    │
                                       │                     │
                                       v                     │
                                    rerank                   │
                                       │                     │
                                       v                     │
                               answer_output <───────────────┘
                                       │
                                       v
                                      END
    """

    # 1. 定义LangGraph工作流
    workflow = StateGraph(QueryGraphState) # type:ignore

    # 2. 实例化节点
    nodes = {
        "item_name_confirm": ItemNameConfirmNode(),
        # 虚拟节点
        "multi_search": lambda state: {},
        "search_embedding": _search_updates(VectorSearchNode(), "embedding_chunks"),
        "search_embedding_hyde": _search_updates(HyDeSearchNode(), "hyde_embedding_chunks"),
        "query_kg": _search_updates(KnowledgeGraphSearchNode(), "kg_chunks", "kg_triples"),
        "web_search_mcp": _search_updates(McpSearchNode(), "web_search_docs"),
        # 多路搜索汇合（虚节点）
        "join": lambda state: {},
        "rrf": RrfNode(),
        "rerank": RerankNode(),
        "answer_output": AnswerOutputNode(),
    }

    # 3. 添加节点
    for name, node in nodes.items():
        workflow.add_node(name, node)  # type:ignore

    # 4. 设置入口点
    workflow.set_entry_point("item_name_confirm")

    # 5. 添加条件边：商品名称确认后根据是否有答案路由
    workflow.add_conditional_edges(
        "item_name_confirm",
        route_after_item_confirm,
        {
            False: "multi_search",
            True: "answer_output"
        }
    )

    # 6. 多路搜索分发（并行执行）
    search_nodes = ["search_embedding", "search_embedding_hyde", "query_kg", "web_search_mcp"]
    for name in search_nodes:
        workflow.add_edge("multi_search", name)

    # 7. 多路搜索汇合
    workflow.add_edge(search_nodes, "join")

    # 8. 顺序边
    workflow.add_edge("join", "rrf")
    workflow.add_edge("rrf", "rerank")
    workflow.add_edge("rerank", "answer_output")
    workflow.add_edge("answer_output", END)

    # 9. 返回可运行的状态
    return workflow.compile()


# 创建全局图实例
query_app = create_query_graph()









# -----------------------------------------
# 测试
# -----------------------------------------
def test_run_query(
        query: str,
        session_id: str = "",
        item_names: list = None,
        is_stream: bool = False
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
