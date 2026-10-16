"""单题教学重要性：读取当前用户真实题目，不接收客户端题干或统计快照。"""
import hashlib
import json
import os

import httpx
from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from knowledge.api.notebook_index_router import verified_owner
from knowledge.processor.query_process.node.review_plan_node import CandidateResult, ReviewPlanNode

router = APIRouter(prefix='/review', tags=['复习'])
ASSESSMENT_VERSION = 'teaching-importance-v1'


class ImportanceRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    entry_id: str = Field(min_length=1, max_length=64)


def source_fingerprint(item):
    fields = ('question', 'correct_answer', 'material', 'tags', 'content_truncated', 'has_visual_content')
    encoded = json.dumps({key: item[key] for key in fields}, ensure_ascii=False,
                         sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(encoded.encode('utf-8')).hexdigest()


@router.post('/importance')
def assess_importance(payload: ImportanceRequest, authorization: str = Header(default='')):
    if not authorization:
        raise HTTPException(401, '请先登录')
    verified_owner(authorization)
    filters = {'notebook_ids': [], 'entry_ids': [payload.entry_id], 'knowledge_point': '',
               'subject': '', 'scope': 'all', 'limit': 1}
    try:
        base = os.getenv('NOTES_API_URL', 'http://127.0.0.1:8000').rstrip('/')
        with httpx.Client(timeout=30, trust_env=False) as client:
            response = client.post(f'{base}/api/review-agent/review-candidates', json=filters,
                                   headers={'Authorization': authorization})
        if response.status_code in (401, 403, 404):
            raise HTTPException(response.status_code, '登录无效或题目不可用')
        response.raise_for_status()
        result = CandidateResult.model_validate(response.json()).model_dump()
        if result['filters'] != filters or [row['id'] for row in result['items']] != [payload.entry_id]:
            raise ValueError('题目范围不一致')
    except (httpx.HTTPError, ValueError, TypeError) as exc:
        raise HTTPException(502, '暂时无法读取可靠题目') from exc
    item = result['items'][0]
    fingerprint = source_fingerprint(item)
    rows, status = ReviewPlanNode()._rerank([item])
    return {'entry_id': payload.entry_id, 'assessment': rows[0]['importance_assessment'],
            'weight': rows[0]['importance_weight'], 'status': status,
            'as_of': result['as_of'], 'source_fingerprint': fingerprint,
            'assessment_version': ASSESSMENT_VERSION}
