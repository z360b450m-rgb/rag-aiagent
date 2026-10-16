"""
任务相关 Schema 定义
"""

from typing import List
from pydantic import BaseModel, Field


class ImportLogEntry(BaseModel):
    id: int
    timestamp: str
    node: str
    level: str
    logger: str
    message: str


class TaskStatusResponse(BaseModel):
    """任务状态响应"""
    status: str = Field(..., description="任务状态")
    done_list: List[str] = Field(..., description="已完成节点列表")
    running_list: List[str] = Field(..., description="正在运行节点列表")
    logs: List[ImportLogEntry] = Field(default_factory=list, description="任务的增量节点日志")
    log_cursor: int = 0
    has_more_logs: bool = False
    logs_truncated: bool = False
    error: str = ''
