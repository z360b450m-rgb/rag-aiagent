"""查询相关 Schema 定义"""

from typing import Optional, List, Literal
from uuid import UUID
from pydantic import BaseModel, Field, ConfigDict


class EntryRequest(BaseModel):
    """显式卡片操作；ID仍须通过业务后端重新校验归属。"""
    model_config = ConfigDict(extra='forbid')
    entry_id: str = Field(min_length=1, max_length=64)
    action: Literal['arrange_review', 'learn_knowledge', 'discuss_question']


class QueryRequest(BaseModel):
    query: str = Field(..., description="查询内容")
    session_id: Optional[str] = Field(None, description="会话ID，不传则自动生成")
    is_stream: bool = Field(True, description="是否流式返回，默认开启并展示处理说明")
    kb_ids: List[UUID] = Field(default_factory=list, max_length=20, description='选中的知识库')
    entry_request: Optional[EntryRequest] = None


class QueryResponse(BaseModel):
    message: str = Field(..., description="响应消息")
    session_id: str = Field(..., description="会话ID")
    answer: str = Field("", description="生成的答案")
    clarification_choices: List[dict] = Field(default_factory=list, description='可执行回答选项')


class StreamSubmitResponse(BaseModel):
    message: str = Field(..., description="响应消息")
    session_id: str = Field(..., description="会话ID")
    task_id: str = Field(..., description="任务ID，前端用此 ID 建立 SSE 连接")


class HistoryItem(BaseModel):
    id: str = Field("", alias="_id")
    session_id: str = ""
    role: str = ""
    text: str = ""
    rewritten_query: str = ""
    item_names: List[str] = Field(default_factory=list)
    ts: Optional[float] = None


class HistoryResponse(BaseModel):
    session_id: str
    items: List[HistoryItem]
