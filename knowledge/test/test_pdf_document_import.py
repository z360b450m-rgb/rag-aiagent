import base64
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import MagicMock, patch

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from knowledge.services import pdf_document_import as service
from knowledge.services.pdf_question_import import validate_pdf
from knowledge.api import pdf_document_import_router as api


class DocumentImportTests(TestCase):
    def test_parse_endpoint_requires_login_and_handles_file_and_parser_errors(self):
        app = FastAPI()
        app.include_router(api.router)
        def owner(header):
            if header != 'Bearer valid':
                raise HTTPException(401, '请先登录')
            return 'alice'
        with patch.object(api, 'verified_owner', side_effect=owner), patch.object(api, 'parse_pdf_document', return_value={'content': '# 教材', 'page_count': 300, 'assets': []}) as parser, TestClient(app) as client:
            headers = {'Authorization': 'Bearer valid'}
            def upload(name='source.pdf', data=b'%PDF-1.7', auth=headers):
                return client.post('/document-import/parse', headers=auth, files={'file': (name, data)})
            self.assertEqual(upload(auth={}).status_code, 401)
            self.assertEqual(upload(name='source.txt').status_code, 422)
            self.assertEqual(upload(data=b'').status_code, 422)
            with patch.object(api, 'MAX_FILE_BYTES', 3):
                self.assertEqual(upload().status_code, 413)
            self.assertEqual(parser.call_count, 0)
            self.assertEqual(upload().json()['page_count'], 300)
            temporary_source = parser.call_args.args[0]
            self.assertFalse(temporary_source.exists())
            parser.side_effect = ValueError('PDF 页数需为 1—300 页')
            self.assertEqual(upload().status_code, 422)

    def test_preserves_full_document_tables_formulas_and_deduplicated_images(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / 'source.pdf'
            source.write_bytes(b'%PDF-1.7\nfixture')
            images = root / 'images'
            images.mkdir()
            data = base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+j3ioAAAAASUVORK5CYII=')
            (images / 'figure.png').write_bytes(data)
            (root / 'source.md').write_text('# 学习资料\n\n$F=ma$\n\n| A | B |\n| --- | --- |\n| 1 | 2 |\n\n![图](images/figure.png)\n<img src="images/figure.png">', encoding='utf-8')
            with patch.object(service, 'validate_pdf', return_value=300), patch.object(service, 'run_mineru', return_value=root / 'source_content_list.json'):
                result = service.parse_pdf_document(source, root)
            self.assertEqual(result['page_count'], 300)
            self.assertIn('$F=ma$', result['content'])
            self.assertIn('| 1 | 2 |', result['content'])
            self.assertEqual(len(result['assets']), 1)
            self.assertEqual(result['content'].count('knowledge-asset:'), 2)
            self.assertEqual(base64.b64decode(result['assets'][0]['content_base64']), data)

    def test_missing_or_escaping_images_are_rejected(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / 'source.pdf'
            for reference in ('../outside.png', 'images/missing.png'):
                (root / 'source.md').write_text(f'![图]({reference})', encoding='utf-8')
                with patch.object(service, 'validate_pdf', return_value=1), patch.object(service, 'run_mineru', return_value=root / 'source_content_list.json'):
                    with self.assertRaisesRegex(ValueError, '图片缺失或路径无效'):
                        service.parse_pdf_document(source, root)

    def test_pdf_page_boundary_accepts_300_and_rejects_301(self):
        with TemporaryDirectory() as temporary:
            source = Path(temporary) / 'source.pdf'
            source.write_bytes(b'%PDF-1.7\nfixture')
            document = MagicMock()
            document.__enter__.return_value = document
            with patch('knowledge.services.pdf_question_import.pdfplumber.open', return_value=document):
                document.pages = range(300)
                self.assertEqual(validate_pdf(source), 300)
                document.pages = range(301)
                with self.assertRaisesRegex(ValueError, '1—300'):
                    validate_pdf(source)
