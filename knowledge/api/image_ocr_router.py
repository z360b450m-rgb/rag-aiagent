"""Authenticated image OCR; no knowledge indexing or question generation."""
import logging

from fastapi import APIRouter, Depends, File, Header, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from knowledge.api.notebook_index_router import verified_owner
from knowledge.services.image_ocr import MAX_IMAGE_BYTES, recognize_image

router = APIRouter(tags=['图片转文字'])
logger = logging.getLogger(__name__)


def require_owner(authorization: str = Header(default='')):
    return verified_owner(authorization)


@router.post('/image-ocr')
async def image_ocr(file: UploadFile = File(...), owner: str = Depends(require_owner)):
    data = await file.read(MAX_IMAGE_BYTES + 1)
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(413, '图片不能超过 20 MB')
    try:
        return await run_in_threadpool(recognize_image, data)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except TimeoutError as exc:
        raise HTTPException(503, str(exc)) from exc
    except Exception as exc:
        logger.exception('MinerU image OCR failed')
        raise HTTPException(503, '文字识别暂时不可用，请重试或仅插入图片') from exc
