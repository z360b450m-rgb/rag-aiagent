"""Authenticated PDF conversion for learning libraries."""
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi import APIRouter, File, Header, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from knowledge.api.notebook_index_router import verified_owner
from knowledge.services.pdf_question_import import MAX_FILE_BYTES
from knowledge.services.pdf_document_import import parse_pdf_document

router = APIRouter(tags=['PDF学习资料导入'])


@router.post('/document-import/parse')
async def parse(file: UploadFile = File(...), authorization: str = Header(default='')):
    await run_in_threadpool(verified_owner, authorization)
    name = Path((file.filename or '').replace('\\', '/')).name
    if not name.lower().endswith('.pdf') or len(name) > 255:
        raise HTTPException(422, '请选择 PDF 文件')
    with TemporaryDirectory(prefix='knowledge-pdf-') as temporary:
        root = Path(temporary)
        source = root / 'source.pdf'
        size = 0
        with source.open('wb') as target:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_FILE_BYTES:
                    raise HTTPException(413, 'PDF 不能超过 100 MB')
                target.write(chunk)
        if not size:
            raise HTTPException(422, 'PDF 文件为空')
        try:
            return await run_in_threadpool(parse_pdf_document, source, root / 'mineru')
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except Exception as exc:
            raise HTTPException(503, 'PDF 解析未完成，请检查解析服务后重试') from exc
