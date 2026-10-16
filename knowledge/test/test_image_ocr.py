from io import BytesIO
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from knowledge.api import image_ocr_router as api
from knowledge.services import image_ocr as service


def picture():
    output = BytesIO()
    Image.new('RGBA', (20, 10), (0, 0, 0, 0)).save(output, format='PNG')
    return output.getvalue()


class ImageOcrTests(unittest.TestCase):
    def test_decode_validates_bytes_and_transparency(self):
        image = service.decode_image(picture())
        self.assertEqual(image.getpixel((0, 0)), (255, 255, 255))
        for data in (b'', b'not an image', b'%PDF-1.7'):
            with self.assertRaises(ValueError):
                service.decode_image(data)
        with patch.object(service, 'MAX_IMAGE_PIXELS', 1):
            with self.assertRaises(ValueError):
                service.decode_image(picture())

    def test_real_engine_adapter_keeps_order_empty_pages_and_plain_text(self):
        from types import SimpleNamespace
        model = SimpleNamespace(ocr=lambda image: [None, [
            [[], ('题干 <script>alert(1)</script>', .99)],
            [[], ('A. 30万人次以上', .98)], [[], ('', .9)],
            [[], ('B. 30万人次以内', .99)],
        ]])
        with patch.object(service, '_model', model):
            result = service.recognize_image(picture())
        self.assertEqual(result['text'], '题干 <script>alert(1)</script>\nA. 30万人次以上\nB. 30万人次以内')
        self.assertEqual(result['engine'], 'mineru-ocr')
        self.assertFalse(service._lock.locked())

    def test_route_requires_login_and_rejects_invalid_images(self):
        app = FastAPI()
        app.include_router(api.router)
        with TestClient(app) as client:
            self.assertEqual(client.post('/image-ocr', files={'file': ('a.png', picture())}).status_code, 401)
            app.dependency_overrides[api.require_owner] = lambda: 'alice'
            self.assertEqual(client.post('/image-ocr', files={'file': ('a.png', b'fake')}).status_code, 422)
            with patch.object(api, 'recognize_image', return_value={'text': '文字', 'engine': 'mineru-ocr'}):
                self.assertEqual(client.post('/image-ocr', files={'file': ('a.png', picture())}).json()['text'], '文字')
            with patch.object(api, 'recognize_image', side_effect=RuntimeError('private path')):
                response = client.post('/image-ocr', files={'file': ('a.png', picture())})
                self.assertEqual(response.status_code, 503)
                self.assertNotIn('private path', response.text)


if __name__ == '__main__':
    unittest.main()
