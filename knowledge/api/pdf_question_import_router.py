"""已授权的 PDF 错题解析，不进入资料向量化/业务写入分支。"""
import os
import hashlib
from pathlib import Path
from uuid import UUID, uuid4

from fastapi import APIRouter, File, Form, Header, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from knowledge.api.notebook_index_router import verified_owner
from knowledge.services.pdf_question_import import MAX_FILE_BYTES, PdfParseCancelled, parse_pdf_questions

router = APIRouter(tags=['PDF错题解析'])


def parse_work(owner: str, job_id: UUID):
    root = Path(os.getenv('PDF_QUESTION_IMPORT_WORK_DIR', str(Path(__file__).resolve().parents[1]/'temp_data'/'question-imports')))
    return root / hashlib.sha256(owner.encode()).hexdigest() / str(job_id)


@router.post('/question-import/{job_id}/cancel')
def cancel(job_id: UUID, authorization: str = Header(default='')):
    owner = verified_owner(authorization)
    work = parse_work(owner, job_id)
    # 持久标记支持跨进程取消，也能覆盖取消先于解析请求到达的情况。
    work.mkdir(parents=True, exist_ok=True)
    (work / 'cancelled').touch()
    return {'status': 'cancellation_requested'}


@router.post('/question-import/parse')
async def parse(file: UploadFile = File(...), authorization: str = Header(default=''),
                job_id: UUID | None = Form(default=None)):
    owner = verified_owner(authorization)
    name = Path((file.filename or '').replace('\\','/')).name
    if not name.lower().endswith('.pdf') or len(name)>255:
        raise HTTPException(422, '请选择 PDF 文件')
    root = Path(os.getenv('PDF_QUESTION_IMPORT_WORK_DIR', str(Path(__file__).resolve().parents[1]/'temp_data'/'question-imports')))
    work = parse_work(owner, job_id) if job_id else root / str(uuid4())
    work.mkdir(parents=True, exist_ok=True)
    def check_cancelled():
        if (work / 'cancelled').exists():
            raise PdfParseCancelled('PDF 解析已取消')
    if (work / 'cancelled').exists():
        raise HTTPException(409, 'PDF 解析已取消')
    source = work / 'source.pdf'
    if source.exists():
        raise HTTPException(409, '该 PDF 解析任务已提交')
    size = 0
    with source.open('wb') as target:
        while chunk := await file.read(1024*1024):
            size += len(chunk)
            if size > MAX_FILE_BYTES:
                raise HTTPException(413, 'PDF 不能超过 100 MB')
            target.write(chunk)
    if not size:
        raise HTTPException(422, 'PDF 文件为空')
    try:
        return await run_in_threadpool(parse_pdf_questions, source, work/'mineru', name,
                                      cancel_check=check_cancelled)
    except PdfParseCancelled as exc:
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(503, 'PDF 解析服务未完成，请检查任务日志后重试') from exc
