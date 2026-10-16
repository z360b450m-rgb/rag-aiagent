import os

import httpx
from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field, StrictInt

from knowledge.api.notebook_index_router import verified_owner
from knowledge.processor.query_process.node.review_plan_node import CandidateResult
from knowledge.services.review_bundle import recall_terms, assemble_bundle
from knowledge.services.review_recall import semantic_recall, hydrate_recalled

router = APIRouter(prefix='/review', tags=['关联复习组题'])


class BundleRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    entry_id: str = Field(min_length=1, max_length=64)
    limit: StrictInt = Field(default=10, ge=4, le=10)


@router.post('/bundle')
def prepare_bundle(payload: BundleRequest, authorization: str = Header(default='')):
    owner = verified_owner(authorization)
    base = os.getenv('NOTES_API_URL', 'http://127.0.0.1:8000').rstrip('/')
    filters = {'notebook_ids': [], 'entry_ids': [payload.entry_id], 'knowledge_point': '', 'subject': '', 'scope': 'all', 'limit': 1}
    try:
        with httpx.Client(timeout=25, trust_env=False) as client:
            def read(path, body):
                response = client.post(base+path, json=body, headers={'Authorization': authorization})
                if response.status_code in (401, 403, 404):
                    raise HTTPException(response.status_code, '登录无效或题目不可用')
                response.raise_for_status()
                return CandidateResult.model_validate(response.json()).model_dump()
            seed = read('/api/review-agent/review-candidates', filters)
            if seed['filters'] != filters or [row['id'] for row in seed['items']] != [payload.entry_id]:
                raise ValueError('锚点题不匹配')
            anchor = seed['items'][0]
            ids, retrieval, recall_reasons = semantic_recall(owner, anchor)
            recalled = hydrate_recalled(read, anchor, ids)
            retrieval['hydrated_count'] = len(recalled)
            if len(recalled) < len(ids):
                retrieval['status'] = 'partial'
                retrieval['warnings'].append('部分索引题目已删除或移出当前错题本，已剔除。')
            expected = {**filters, 'notebook_ids': [anchor['notebook_id']], 'entry_ids': [], 'limit': 50}
            merged = {row['id']: row for row in recalled}
            truncated = False
            as_of = seed['as_of']
            if len(merged) < 3:
                candidates = read('/api/review-agent/related-candidates',
                    {'anchor_entry_id': payload.entry_id, 'concepts': recall_terms(anchor), 'limit': 50})
                if candidates['filters'] != expected or any(row['notebook_id'] != anchor['notebook_id'] for row in candidates['items']):
                    raise ValueError('关联候选超出当前错题本')
                for row in candidates['items']:
                    if row['id'] != anchor['id']:
                        merged.setdefault(row['id'], row)
                truncated = candidates['truncated']
                as_of = candidates['as_of']
            if len(merged) < 3:
                # 索引或关键词候选不足3题时，才用当前本的风险候选补足。
                broader = read('/api/review-agent/review-candidates', expected)
                if broader['filters'] != expected or any(row['notebook_id'] != anchor['notebook_id'] for row in broader['items']):
                    raise ValueError('补充候选超出当前错题本')
                for row in broader['items']:
                    if row['id'] != anchor['id']:
                        merged.setdefault(row['id'], row)
                truncated = truncated or broader['truncated']
                as_of = broader['as_of']
        return {**assemble_bundle(anchor, list(merged.values())[:49], payload.limit, recall_reasons=recall_reasons), 'anchor_entry_id': payload.entry_id,
                'notebook_id': anchor['notebook_id'], 'candidate_truncated': truncated or len(merged)>49,
                'as_of': as_of, 'bundle_version': 'related-review-v1', 'retrieval': retrieval}
    except (httpx.HTTPError, ValueError, TypeError) as exc:
        raise HTTPException(502, '暂时无法读取可靠的关联题目') from exc
