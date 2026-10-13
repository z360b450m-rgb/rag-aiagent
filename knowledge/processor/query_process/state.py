"""查询流程状态类型定义

定义完整的查询状态结构和辅助函数。
"""

from typing import TypedDict, List, Optional
import copy


class QueryGraphState(TypedDict):
    """
    Represents the state of our query graph.
    Attributes:
    各个属性的结构
    """
    session_id: str # 会话ID
    user_id: str # 业务后端校验登录身份后传入，不能信任前端声明
    current_question: Optional[dict] # 当前题目及作答
    search_scope: str # document或wrong_entry，空字符串表示自动判断
    request_plan: dict # 模型提取的操作和对象，不接受模型生成业务ID
    active_context: dict # 上轮保存的已确认任务范围
    task_context: dict # 本轮准备保存的任务范围
    notebook_ids: list # 已校验的错题本ID
    history_loaded: bool # 历史已由入口统一读取
    stats_access_token: str # 仅内存转发登录凭证，不写历史
    stats_result: dict # MySQL确定性统计结果
    kb_ids: list # 选中的知识库ID，检索必须限定范围
    task_id: str # 本次查询任务ID
    message_id: str # 消息ID
    original_query: str # 原始查询
    route: str # 意图识别路线 chat、rag 或 stats
    route_reason: str # 路线判断依据
    embedding_chunks: list # 已向量化的切片
    hyde_embedding_chunks: list # 已向量化的假设性问题切片
    rrf_chunks: list # rrf排序后的切片
    web_search_docs: list # 搜索结果
    reranked_docs: list  # 排序后的文档
    prompt: str  #提示词
    answer: str #答案
    item_names: List[str] # 商品名称
    rewritten_query: str  #重写答案
    history: list   # 历史对话
    is_stream: bool # 是否流式输出
    kg_chunks: list # 知识图谱切片
    kg_triples: list # 知识图谱关系


# ==================== 默认状态 ====================

DEFAULT_STATE: QueryGraphState = {
    "session_id": "",               # 会话ID
    "user_id": "",
    "current_question": None,
    "search_scope": "",
    "history_loaded": False,
    "request_plan": {},
    "active_context": {},
    "task_context": {},
    "notebook_ids": [],
    "stats_access_token": "",
    "stats_result": {},
    "kb_ids": [],
    "task_id": "",                  # 任务ID
    "message_id": "",               # 消息ID
    "original_query": "",           # 原始查询
    "route": "",                    # 意图识别路线
    "route_reason": "",             # 路线判断依据
    "embedding_chunks": [],         # 已向量化的切片
    "hyde_embedding_chunks": [],    # 已向量化的假设性问题切片
    "rrf_chunks": [],               # rrf排序后的切片
    "web_search_docs": [],          # 搜索结果
    "reranked_docs": [],            # 排序后的文档
    "prompt": "",                   # 提示词
    "answer": "",                   # 答案
    "item_names": [],               # 商品名称
    "rewritten_query": "",          # 重写查询
    "history": [],                  # 历史对话
    "is_stream": False,             # 是否流式输出 (默认设为 False)
    "kg_chunks": [],                # 知识图谱切片
    "kg_triples": []                # 知识图谱关系
}

def create_default_state(**overrides) -> QueryGraphState:
    """创建默认状态，支持字段覆盖。

    Args:
        **overrides: 要覆盖的字段键值对。

    Returns:
        新的状态实例，包含默认值和覆盖值。

    """
    state = copy.deepcopy(DEFAULT_STATE)
    state.update(overrides)
    return state


def get_default_state() -> QueryGraphState:
    """获取默认状态副本。

    Returns:
        状态副本，避免修改全局默认值。
    """
    return copy.deepcopy(DEFAULT_STATE)


graph_default_state = DEFAULT_STATE
