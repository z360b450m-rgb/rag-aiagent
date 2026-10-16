"""已登录用户的聊天标题生成接口。"""
import logging

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from knowledge.api.notebook_index_router import verified_owner
from knowledge.services.chat_title_service import generate_chat_title

router = APIRouter(tags=['对话标题'])
logger = logging.getLogger(__name__)


class TitleRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    session_id: str = Field(min_length=1, max_length=200)


@router.post('/chat-title')
def chat_title(payload: TitleRequest, authorization: str = Header(default='')):
    if not authorization:
        raise HTTPException(401, '请先登录')
    owner = verified_owner(authorization)
    try:
        return {'title': generate_chat_title(payload.session_id, owner)}
    except Exception as exc:
        logger.warning('Chat title generation failed: %s', type(exc).__name__)
        raise HTTPException(503, '暂时无法生成标题') from exc
