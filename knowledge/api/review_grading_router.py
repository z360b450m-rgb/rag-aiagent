"""只读判卷接口；身份和当前题目由业务后端重新校验。"""
import os

import httpx
from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator

from knowledge.api.notebook_index_router import verified_owner
from knowledge.api.review_importance_router import source_fingerprint
from knowledge.processor.query_process.node.review_plan_node import CandidateResult
from knowledge.services.review_grading import grade_answer

router = APIRouter(prefix='/review', tags=['复习判卷'])


class GradeRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    entry_id: str = Field(min_length=1, max_length=64)
    answer_text: str = Field(min_length=1, max_length=20000)
    explanation_text: str = Field(default='', max_length=20000)

    @field_validator('answer_text')
    @classmethod
    def nonempty(cls, value):
        if not value.strip():
            raise ValueError('请填写作答')
        return value.strip()


@router.post('/grade')
def grade(payload: GradeRequest, authorization: str = Header(default='')):
    verified_owner(authorization)
    filters = {'notebook_ids': [], 'entry_ids': [payload.entry_id], 'knowledge_point': '',
               'subject': '', 'scope': 'all', 'limit': 1}
    try:
        base = os.getenv('NOTES_API_URL', 'http://127.0.0.1:8000').rstrip('/')
        with httpx.Client(timeout=20, trust_env=False) as client:
            response = client.post(f'{base}/api/review-agent/review-candidates', json=filters,
                                  headers={'Authorization': authorization})
        if response.status_code in (401, 403, 404):
            raise HTTPException(response.status_code, '登录无效或题目不可用')
        response.raise_for_status()
        result = CandidateResult.model_validate(response.json()).model_dump()
        if result['filters'] != filters or [item['id'] for item in result['items']] != [payload.entry_id]:
            raise ValueError('返回题目不一致')
    except (httpx.HTTPError, ValueError, TypeError) as exc:
        raise HTTPException(502, '暂时无法读取可靠题目') from exc
    item = result['items'][0]
    return {**grade_answer(item, payload.answer_text, payload.explanation_text.strip()),
            'entry_id': payload.entry_id, 'source_fingerprint': source_fingerprint(item)}
