"""Interactive image-to-text using MinerU's installed OCR component."""
from io import BytesIO
import threading
import warnings

from PIL import Image, ImageOps, UnidentifiedImageError

MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
_lock = threading.Lock()
_model = None


def decode_image(data: bytes):
    if not data or len(data) > MAX_IMAGE_BYTES:
        raise ValueError('请选择不超过 20 MB 的图片')
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(BytesIO(data)) as source:
                if source.format not in {'PNG', 'JPEG', 'WEBP', 'BMP', 'TIFF', 'GIF'}:
                    raise ValueError('请选择 PNG、JPEG、WebP、BMP、TIFF 或 GIF 图片')
                if source.width * source.height > MAX_IMAGE_PIXELS:
                    raise ValueError('图片尺寸过大，请先裁剪后识别')
                image = ImageOps.exif_transpose(source).convert('RGBA')
                background = Image.new('RGBA', image.size, 'white')
                background.alpha_composite(image)
                return background.convert('RGB')
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError,
            Image.DecompressionBombWarning) as exc:
        raise ValueError('图片格式无效或尺寸过大，请重新选择图片') from exc


def recognize_image(data: bytes) -> dict:
    image = decode_image(data)
    # Cache only the model, never users' image bytes or recognition results.
    if not _lock.acquire(timeout=30):
        image.close()
        raise TimeoutError('文字识别繁忙，请稍后重试')
    try:
        global _model
        import numpy as np
        if _model is None:
            from mineru.model.ocr.pytorch_paddle import PytorchPaddleOCR
            _model = PytorchPaddleOCR(lang='ch', enable_merge_det_boxes=False,
                                     det_limit_side_len=1920)
        pixels = np.asarray(image)[:, :, ::-1].copy()  # MinerU expects BGR.
        result = _model.ocr(pixels)
        lines = []
        for page in result or []:
            for _box, (text, _score) in page or []:
                if isinstance(text, str) and text.strip():
                    lines.append(text.strip())
        text = '\n'.join(lines)
        if len(text) > 200_000:
            raise ValueError('识别文字过多，请分块裁剪后识别')
        return {'text': text, 'engine': 'mineru-ocr'}
    finally:
        image.close()
        _lock.release()
