"""LangGraph 工作流装配 + SQLite checkpoint。"""
import sqlite3
from functools import lru_cache

from langgraph.graph import END, StateGraph
from langgraph.checkpoint.sqlite import SqliteSaver

from src.config import SQLITE_CHECKPOINT_PATH
from src.nodes import (
    decide_route,
    decide_to_generate,
    generate_direct_chat,
    generate_rag_answer,
    grade_documents,
    retrieve,
    rewrite_query,
    route_question,
)
from src.state import AgentState


def _build_workflow() -> StateGraph:
    workflow = StateGraph(AgentState)

    workflow.add_node("route_question", route_question)
    workflow.add_node("rewrite_query", rewrite_query)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("generate_rag_answer", generate_rag_answer)
    workflow.add_node("generate_direct_chat", generate_direct_chat)

    workflow.set_entry_point("route_question")

    workflow.add_conditional_edges(
        "route_question",
        decide_route,
        {"rag_path": "rewrite_query", "chat_path": "generate_direct_chat"},
    )
    workflow.add_edge("rewrite_query", "retrieve")
    workflow.add_edge("retrieve", "grade_documents")
    workflow.add_conditional_edges(
        "grade_documents",
        decide_to_generate,
        {"fallback_chat": "generate_direct_chat", "generate": "generate_rag_answer"},
    )
    workflow.add_edge("generate_rag_answer", END)
    workflow.add_edge("generate_direct_chat", END)
    return workflow


@lru_cache(maxsize=1)
def build_graph():
    """编译带 SQLite checkpoint 的 Agent 应用，跨重启保留会话。"""
    conn = sqlite3.connect(SQLITE_CHECKPOINT_PATH, check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    return _build_workflow().compile(checkpointer=checkpointer)
