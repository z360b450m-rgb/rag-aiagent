"""Agent 状态与结构化输出定义。"""
from typing import List, Literal, TypedDict, Optional
from pydantic import BaseModel, Field


class AgentResponse(BaseModel):
    answer: str = Field(description="结合上下文给出的最终回答")
    sources: List[str] = Field(default_factory=list, description="回答所引用的文档片段，无则为空")
    confidence_score: float = Field(default=0.0, description="模型对自己回答的置信度 0.0~1.0")


class RouteDecision(BaseModel):
    destination: Literal["chat", "rag"] = Field(
        description="rag=需要查私有知识库/项目文档；chat=闲聊或通用常识"
    )


class RewriteResult(BaseModel):
    rewritten: str = Field(description="改写后更适合向量检索的查询；若原查询已足够清晰可保持不变")


class GradeDecision(BaseModel):
    relevant: bool = Field(description="该文档片段是否与用户问题真实相关")


class AgentState(TypedDict, total=False):
    question: str
    rewritten_query: str
    route: Literal["chat", "rag"]
    documents: List[str]
    final_output: AgentResponse
    kb_id: str
