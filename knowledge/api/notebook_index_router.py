"""登录用户显式提交的错题向量写入与删除接口。"""
import json
import os
import threading
from typing import Literal
from uuid import UUID

import httpx
from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from knowledge.core.env import load_project_env

load_project_env()
router = APIRouter(tags=['错题索引'])
_write_lock = threading.Lock()


class EntryIndexRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    operation: Literal['upsert', 'delete']
    kb_id: UUID
    notebook_id: str = Field(min_length=1, max_length=64)
    entry_id: str = Field(min_length=1, max_length=64)
    entry: dict | None = None
    question_groups: list[dict] = Field(default_factory=list)


def verified_owner(authorization):
    #1.调用固定业务后端重新验证JWT，身份不能从请求数据指定。
    if not authorization.startswith('Bearer '):
        raise HTTPException(401, '请先登录')
    url = os.getenv('NOTES_API_URL', 'http://127.0.0.1:8000').rstrip('/')
    try:
        with httpx.Client(timeout=15, trust_env=False) as client:
            response = client.get(f'{url}/api/users/me', headers={'Authorization': authorization})
        if response.status_code in (401, 403):
            raise HTTPException(401, '登录已过期或无效')
        response.raise_for_status()
        owner = response.json()['id']
        if not isinstance(owner, str) or not owner:
            raise ValueError('Invalid owner')
        return owner
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        raise HTTPException(503, '错题登录服务暂时不可用') from exc


def delete_entry_index(user_id, kb_id, notebook_id, entry_id):
    #2.删除只作用于当前用户、知识库、错题本和该题，不清空集合。
    from knowledge.utils.milvus_util import get_milvus_client
    from knowledge.processor.import_process.config import get_config
    config = get_config()
    if config.wrong_entries_collection == config.chunks_collection:
        raise ValueError('错题集合与资料集合不能相同')
    from knowledge.services.wrong_entry.runtime import delete_index
    delete_index(user_id, kb_id, notebook_id, entry_id)
    client = get_milvus_client()
    if client is None:
        raise ValueError('Milvus unavailable')
    if not client.has_collection(collection_name=config.wrong_entries_collection):
        return
    expression = ' and '.join(f'{key} == {json.dumps(value, ensure_ascii=False)}' for key, value in {
        'user_id': user_id, 'kb_id': kb_id, 'notebook_id': notebook_id,
        'entry_id': entry_id, 'source_type': 'wrong_entry',
    }.items())
    client.delete(collection_name=config.wrong_entries_collection, filter=expression)
    client.flush(collection_name=config.wrong_entries_collection)


def upsert_entry_index(owner, payload):
    from knowledge.processor.import_process.main_graph import run_wrong_entry_graph
    if not payload.entry or payload.entry.get('id') != payload.entry_id or \
            payload.entry.get('notebook_id') != payload.notebook_id or payload.entry.get('user_id') != owner:
        raise HTTPException(422, '错题归属或ID不一致')
    from knowledge.services.document_library_service import owned_library
    try:
        library = owned_library(owner, str(payload.kb_id))
    except KeyError as exc:
        raise HTTPException(404, '目标知识库不存在') from exc
    if library['status'] not in ('empty', 'ready'):
        raise HTTPException(409, '目标知识库正在处理或已停止，暂不能写入错题索引')
    result = run_wrong_entry_graph(user_id=owner, entries=[payload.entry],
                                  question_groups=payload.question_groups, kb_id=str(payload.kb_id))
    # The semantic publisher already flushed and verified its dedicated collection and graph.
    return result['publication_result']['view_count']


@router.post('/index/wrong-entry')
def write_entry(payload: EntryIndexRequest, authorization: str = Header(default='')):
    owner = verified_owner(authorization)
    #3.同一服务的写入串行执行，防止旧版本清理与另一次写入交叉。
    with _write_lock:
        try:
            if payload.operation == 'delete':
                delete_entry_index(owner, str(payload.kb_id), payload.notebook_id, payload.entry_id)
                count = 0
            else:
                count = upsert_entry_index(owner, payload)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(503, '错题索引未完成，请检查向量模型与Milvus后重试') from exc
    return {'status': 'completed', 'chunk_count': count}
