"""Authenticated server library management, persistent import and progress."""
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, File, Form, Header, HTTPException, UploadFile, Query
from fastapi import Path as ApiPath
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from knowledge.api.notebook_index_router import verified_owner
from knowledge.services import document_library_service as service

router = APIRouter(prefix='/knowledge/libraries', tags=['知识库资料'])


@router.post('/{ident}/summary')
def summarize(ident: UUID, authorization: str = Header(default='')):
    from knowledge.services.library_content_service import summarize_library
    owner = verified_owner(authorization)
    try:
        service.owned_library(owner, str(ident))
    except KeyError as exc:
        raise HTTPException(404, '知识库不存在') from exc
    summarize_library(owner, str(ident))
    return service.public_library(service.owned_library(owner, str(ident)))


@router.get('/{ident}/entries')
def list_entries(ident: UUID, q: str = Query(default='', max_length=200),
                 offset: int = Query(default=0, ge=0), limit: int = Query(default=20, ge=1, le=50),
                 authorization: str = Header(default='')):
    from knowledge.services.library_content_service import list_questions
    owner = verified_owner(authorization)
    try:
        return list_questions(owner, str(ident), q, offset, limit)
    except KeyError as exc:
        raise HTTPException(404, '知识库不存在') from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.get('/{ident}/entries/{notebook_id}/{entry_id}')
def entry_detail(ident: UUID, notebook_id: str = ApiPath(min_length=1, max_length=64),
                 entry_id: str = ApiPath(min_length=1, max_length=64), authorization: str = Header(default='')):
    from knowledge.services.library_content_service import question_detail
    owner = verified_owner(authorization)
    try:
        return question_detail(owner, str(ident), notebook_id, entry_id)
    except KeyError as exc:
        raise HTTPException(404, '知识库或已入库错题不存在') from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.delete('/{ident}/entries/{notebook_id}/{entry_id}')
def remove_entry(ident: UUID, notebook_id: str = ApiPath(min_length=1, max_length=64),
                 entry_id: str = ApiPath(min_length=1, max_length=64), authorization: str = Header(default='')):
    from knowledge.api.notebook_index_router import _write_lock, delete_entry_index
    from knowledge.services.library_content_service import summarize_library
    owner = verified_owner(authorization)
    try:
        service.owned_library(owner, str(ident))
    except KeyError as exc:
        raise HTTPException(404, '知识库不存在') from exc
    try:
        with _write_lock:
            delete_entry_index(owner, str(ident), notebook_id, entry_id)
    except Exception as exc:
        raise HTTPException(503, '错题移除未完成，请重试') from exc
    summarize_library(owner, str(ident))
    return {'removed': True, 'entry_id': entry_id, 'notebook_id': notebook_id}


class LibraryMetadata(BaseModel):
    model_config = ConfigDict(extra='forbid')
    name: str = Field(min_length=1, max_length=255)
    description: str = Field(default='', max_length=2000)


class LibraryUpdate(LibraryMetadata):
    archived: bool = False


@router.get('')
def libraries(authorization: str = Header(default='')):
    owner = verified_owner(authorization)
    return {'items': [service.public_library(row) for row in service.list_libraries(owner)]}


@router.post('')
def create(payload: LibraryMetadata, authorization: str = Header(default='')):
    owner = verified_owner(authorization)
    if not payload.name.strip():
        raise HTTPException(422, '请输入知识库名称')
    return service.public_library(service.create_library(owner, payload.name, payload.description))


@router.patch('/{ident}')
def update(ident: UUID, payload: LibraryUpdate, authorization: str = Header(default='')):
    owner = verified_owner(authorization)
    if not payload.name.strip():
        raise HTTPException(422, '请输入知识库名称')
    try:
        return service.public_library(service.update_library(owner, str(ident), payload.model_dump()))
    except KeyError as exc:
        raise HTTPException(404, '知识库不存在') from exc


@router.post('/import', status_code=202)
@router.post('/{ident}/import', status_code=202)
async def upload(background_tasks: BackgroundTasks, file: UploadFile = File(...),
                 name: str = Form(default='', max_length=255), description: str = Form(default='', max_length=2000),
                 authorization: str = Header(default=''), ident: UUID = None):
    owner = await run_in_threadpool(verified_owner, authorization)
    if ident is not None:
        try:
            reserved = await run_in_threadpool(service.owned_library, owner, str(ident))
        except KeyError as exc:
            raise HTTPException(404, '知识库不存在') from exc
        if reserved['status'] != 'uploading':
            raise HTTPException(409, '导入已停止，请重新选择文件')
    filename = Path((file.filename or '').replace('\\', '/')).name
    suffix = Path(filename).suffix.lower()
    if suffix not in ('.md', '.pdf') or len(filename) > 255:
        raise HTTPException(422, '请选择 Markdown 或 PDF 文件')
    temporary = TemporaryDirectory(prefix='knowledge-library-')
    try:
        source = Path(temporary.name) / filename
        size = 0
        with source.open('wb') as target:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > (100 if suffix == '.pdf' else 5) * 1024 * 1024:
                    raise HTTPException(413, '文件超过允许大小')
                target.write(chunk)
        if not size:
            raise HTTPException(422, '文件内容为空')
        if suffix == '.pdf':
            from knowledge.services.pdf_question_import import validate_pdf
            await run_in_threadpool(validate_pdf, source)
        else:
            try:
                if not source.read_text(encoding='utf-8-sig').strip():
                    raise ValueError('empty')
            except (UnicodeError, ValueError) as exc:
                raise HTTPException(422, 'Markdown 需为非空 UTF-8 文件') from exc
        source_metadata = {'fileName': filename, 'format': suffix[1:], 'size': size}
        if ident is None:
            row = await run_in_threadpool(service.create_library, owner, name.strip() or Path(filename).stem,
                description, source_metadata)
        else:
            from pymongo import ReturnDocument
            row = await run_in_threadpool(service.collection().find_one_and_update,
                {'id': str(ident), 'user_id': owner, 'status': 'uploading', 'cancel_requested': False},
                {'$set': {'source': source_metadata, 'status': 'processing', 'stage': '等待处理', 'import_active': True}},
                return_document=ReturnDocument.AFTER)
            if row is None:
                raise HTTPException(409, '导入已取消')
        background_tasks.add_task(service.import_document, owner, row, temporary, source)
        return service.public_library(row)
    except Exception:
        temporary.cleanup()
        raise


@router.post('/import/reserve', status_code=201)
def reserve(payload: LibraryMetadata, authorization: str = Header(default='')):
    owner = verified_owner(authorization)
    if not payload.name.strip():
        raise HTTPException(422, '请输入知识库名称')
    row = service.create_library(owner, payload.name, payload.description)
    row = service.collection().find_one_and_update({'id': row['id'], 'user_id': owner},
        {'$set': {'status': 'uploading', 'stage': '等待上传文件'}}, return_document=True)
    return service.public_library(row)


def request_action(ident, authorization, background_tasks, delete=False):
    owner = verified_owner(authorization)
    try:
        row = service.request_library_action(owner, str(ident), delete)
    except KeyError as exc:
        raise HTTPException(404, '知识库不存在') from exc
    background_tasks.add_task(service.finish_requested_action, owner, str(ident))
    return service.public_library(row)


@router.post('/{ident}/cancel', status_code=202)
def cancel(ident: UUID, background_tasks: BackgroundTasks, authorization: str = Header(default='')):
    return request_action(ident, authorization, background_tasks)


@router.delete('/{ident}', status_code=202)
def delete(ident: UUID, background_tasks: BackgroundTasks, authorization: str = Header(default='')):
    return request_action(ident, authorization, background_tasks, delete=True)
