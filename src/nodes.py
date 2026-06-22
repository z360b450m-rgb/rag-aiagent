"""LangGraph 节点实现。"""
import time
from typing import Dict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate

from src.config import get_rag_llm, get_router_llm
from src.retrieval import search
from src.state import (
    AgentResponse,
    AgentState,
    GradeDecision,
    RewriteResult,
    RouteDecision,
)


def _invoke_with_retry(runnable, payload, *, attempts: int = 3, label: str = ""):
    """对结构化输出调用做指数退避重试，DeepSeek 偶发连接抖动用得上。"""
    last_err = None
    for i in range(attempts):
        try:
            return runnable.invoke(payload)
        except Exception as e:
            last_err = e
            wait = 0.6 * (2 ** i)
            print(f"    [Retry] {label} 第 {i+1}/{attempts} 次失败: {type(e).__name__}: {e}; {wait:.1f}s 后重试")
            time.sleep(wait)
    raise last_err


# ---------- 路由 ----------
def route_question(state: AgentState) -> Dict:
    print("\n--- [Node] Route: 路由判定中... ---")
    router = get_router_llm().with_structured_output(RouteDecision, method="function_calling")
    prompt = ChatPromptTemplate.from_messages([
        ("system", "你是路由专家：rag=需要查私有项目文档/知识库；chat=日常闲聊或通用常识。仅输出结构化结果。"),
        ("human", "{input}"),
    ])
    decision: RouteDecision = router.invoke(prompt.format(input=state["question"]))
    print(f"    [Decision] -> {decision.destination.upper()}")
    return {"route": decision.destination}


# ---------- Query 改写 ----------
def rewrite_query(state: AgentState) -> Dict:
    print("--- [Node] Rewrite: Query 改写优化中... ---")
    llm = get_router_llm().with_structured_output(RewriteResult, method="function_calling")
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "你是检索优化专家。把用户问题改写为更利于向量检索/关键词匹配的查询，"
         "保留核心实体与术语，去除寒暄。若原问题已清晰可直接返回原文。"),
        ("human", "{q}"),
    ])
    result: RewriteResult = llm.invoke(prompt.format(q=state["question"]))
    rewritten = result.rewritten.strip() or state["question"]
    print(f"    [Rewrite] {state['question']!r} -> {rewritten!r}")
    return {"rewritten_query": rewritten}


# ---------- 检索 ----------
def retrieve(state: AgentState) -> Dict:
    print("--- [Node] Retrieve: 混合检索 + Rerank ---")
    query = state.get("rewritten_query") or state["question"]
    kb_id = state.get("kb_id") or ""
    try:
        docs = search(query, kb_id=kb_id)
    except Exception as e:
        print(f"    [Retrieve] 检索失败: {e}")
        docs = []
    print(f"    [Retrieve] kb={kb_id or 'default'} 召回 {len(docs)} 条")
    return {"documents": docs}


# ---------- 真文档评分 ----------
def grade_documents(state: AgentState) -> Dict:
    print("--- [Node] Grade: LLM 文档相关性过滤 ---")
    docs = state.get("documents", [])
    if not docs:
        return {"documents": []}

    grader = get_router_llm().with_structured_output(GradeDecision, method="function_calling")
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "判断文档片段是否能为回答用户问题提供任何有用依据。\n"
         "判定原则：\n"
         "1. 默认判 true，只有片段与问题完全无关（话题南辕北辙）才判 false。\n"
         "2. 列表型/手册型/词条型片段（如成语手册、术语表、目录），"
         "只要片段中包含问题涉及的实体、关键词或同主题内容，一律判 true。\n"
         "3. 即使片段只覆盖问题的一部分，也判 true —— 由生成器决定如何组合。"),
        ("human", "用户问题: {q}\n\n文档片段:\n{d}"),
    ])

    kept = []
    question = state["question"]
    for d in docs:
        try:
            verdict: GradeDecision = grader.invoke(prompt.format(q=question, d=d))
            if verdict.relevant:
                kept.append(d)
        except Exception as e:
            print(f"    [Grade] 评分失败保守保留: {e}")
            kept.append(d)
    print(f"    [Grade] 有效文档 {len(kept)}/{len(docs)}")
    return {"documents": kept}


# ---------- RAG 生成 ----------
def generate_rag_answer(state: AgentState) -> Dict:
    print("--- [Node] Generate: RAG 结构化生成中... ---")
    documents = state.get("documents", [])
    context_str = "\n\n---\n\n".join(f"[片段{i+1}] {d}" for i, d in enumerate(documents))

    system_prompt = (
        "你是严谨且乐于助人的研发助手。基于下方【核心上下文库】回答用户问题。\n\n"
        "回答策略：\n"
        "1. 优先从上下文中抽取事实作答；对于列举类问题（如'举几个 XX'、"
        "'有哪些 XX'），只要上下文中包含相关条目，就从中**挑选若干个并解释**，"
        "无需上下文穷举所有可能。\n"
        "2. 对于'XX 是什么意思 / 含义 / 解释'等定义类问题，直接引用上下文中的解释。\n"
        "3. 只有当上下文与问题**完全无关**时，answer 才写"
        "'抱歉，在现有文档中未能找到相关依据'，confidence_score 给 0.1。\n"
        "4. 部分覆盖也算有效回答，可基于已有片段作答并把 confidence 适度调低（0.6~0.8）。\n"
        "5. 严禁臆造上下文中不存在的事实；可结合常识做合理的语言组织。\n\n"
        f"【核心上下文库】:\n{context_str}"
    )
    structured = get_rag_llm().with_structured_output(AgentResponse, method="function_calling")
    try:
        response: AgentResponse = _invoke_with_retry(
            structured,
            [SystemMessage(content=system_prompt), HumanMessage(content=state["question"])],
            label="rag_generate",
        )
    except Exception as e:
        print(f"    [Generate] RAG 生成失败: {e}")
        response = AgentResponse(
            answer=f"[服务暂不可用] {type(e).__name__}: {e}",
            sources=documents[:3],
            confidence_score=0.0,
        )
        return {"final_output": response}

    if not response.sources:
        response.sources = documents[:3]
    return {"final_output": response}


# ---------- 闲聊 ----------
def generate_direct_chat(state: AgentState) -> Dict:
    print("--- [Node] Chat: 闲聊直答 ---")
    structured = get_router_llm().with_structured_output(AgentResponse, method="function_calling")
    try:
        response: AgentResponse = _invoke_with_retry(
            structured,
            [
                SystemMessage(content="你是友好的 AI 助手，请直接回答用户问题，并以结构化格式返回。"),
                HumanMessage(content=state["question"]),
            ],
            label="chat",
        )
    except Exception as e:
        print(f"    [Chat] 生成失败: {e}")
        response = AgentResponse(
            answer=f"[服务暂不可用] {type(e).__name__}: {e}",
            sources=[],
            confidence_score=0.0,
        )
    return {"final_output": response}


# ---------- 条件路由 ----------
def decide_route(state: AgentState) -> str:
    return "rag_path" if state.get("route") == "rag" else "chat_path"


def decide_to_generate(state: AgentState) -> str:
    if not state.get("documents"):
        print("    [Decision] 无相关文档 -> 降级闲聊")
        return "fallback_chat"
    return "generate"
