"""Exercise the import page with offline upload/status fixtures (requires Playwright)."""
import json
import os
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[2]


def run():
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True, channel=os.getenv('PLAYWRIGHT_CHANNEL', 'msedge'))
        try:
            page = browser.new_page(viewport={'width': 1100, 'height': 900})
            errors = []
            page.on('pageerror', lambda error: errors.append(str(error)))
            uploaded = []
            calls = []
            def route(request):
                path = urlparse(request.request.url).path
                if path == '/import':
                    request.fulfill(content_type='text/html', body=(ROOT / 'knowledge/front/import.html').read_text(encoding='utf-8'))
                elif path == '/upload':
                    uploaded.append(request.request.post_data_buffer)
                    request.fulfill(json={'task_id': f'task-{len(uploaded)}', 'message': '上传成功'})
                elif path.startswith('/status/'):
                    task = path.rsplit('/', 1)[-1]
                    cursor = int(parse_qs(urlparse(request.request.url).query).get('after', ['0'])[0])
                    calls.append((task, cursor))
                    if task == 'task-1':
                        if cursor == 0:
                            logs = [{'id': i, 'timestamp': '2026-10-14T01:02:03Z', 'node': 'document_split_node', 'level': 'INFO', 'message': f'切分日志 {i}'} for i in range(1, 41)]
                            status = 'processing'
                        elif cursor == 40:
                            logs = [{'id': 41, 'timestamp': '2026-10-14T01:02:04Z', 'node': 'md_image_node', 'level': 'WARNING', 'message': '图片未识别，保留原文'}]
                            status = 'processing'
                        else:
                            # Duplicate delivery must not append a second warning.
                            logs = [{'id': 41, 'timestamp': '2026-10-14T01:02:04Z', 'node': 'md_image_node', 'level': 'WARNING', 'message': '图片未识别，保留原文'},
                                    {'id': 42, 'timestamp': '2026-10-14T01:02:05Z', 'node': 'knowledge_graph_node', 'level': 'INFO', 'message': '<img src=x onerror="window.injected=true"> 导入完成'}]
                            status = 'completed'
                        data = {'status': status, 'done_list': ['上传文件', '检查文件', '文档切分'], 'running_list': ['Markdown图片处理'] if status == 'processing' else [], 'logs': logs, 'log_cursor': logs[-1]['id'], 'has_more_logs': False}
                    else:
                        data = {'status': 'failed', 'done_list': ['上传文件'], 'running_list': ['向量生成'], 'error': '嵌入模型不可用',
                                'logs': [{'id': 1, 'timestamp': '2026-10-14T01:02:03Z', 'node': 'bge_embedding_chunks_node', 'level': 'ERROR', 'message': '嵌入模型不可用'}], 'log_cursor': 1, 'has_more_logs': False}
                    request.fulfill(json=data)
                else:
                    request.fulfill(status=404)
            page.route('http://knowledge-import.test/**', route)
            page.goto('http://knowledge-import.test/import')
            page.locator('#fileInput').set_input_files({'name': '<img onerror=alert(1)>.pdf', 'mimeType': 'application/pdf', 'buffer': b'%PDF-1.7'})
            expect(page.locator('.log-list li')).to_have_count(40)
            first = page.locator('.file-item').first
            expect(first.locator('.log-time').first).to_have_text('09:02:03')
            first.locator('.log-list').evaluate('(el) => el.scrollTop = 0')
            expect(first.locator('.follow-logs')).not_to_be_checked()
            expect(first.locator('.status-badge')).to_have_text('已完成')
            expect(first.locator('.log-list li')).to_have_count(42)
            assert first.locator('.log-list').evaluate('(el) => el.scrollTop') == 0
            expect(first.locator('[role="progressbar"]')).to_have_attribute('aria-valuenow', '100')
            assert page.evaluate('window.injected') is None
            assert first.locator('img').count() == 0
            first.locator('.level-filter').select_option('warning')
            expect(first.locator('.log-list li:visible')).to_have_count(1)
            expect(first.locator('.log-warning')).to_contain_text('图片未识别')
            first.locator('.level-filter').select_option('all')
            first.locator('.follow-logs').check()
            assert first.locator('.log-list').evaluate('(el) => el.scrollTop > 0')
            page.locator('#fileInput').set_input_files({'name': '失败教材.md', 'mimeType': 'text/markdown', 'buffer': '# 教材'.encode()})
            failed = page.locator('.file-item').first
            expect(failed.locator('.status-badge')).to_have_text('导入失败')
            expect(failed.locator('.error-message')).to_have_text('嵌入模型不可用')
            expect(failed.locator('.log-error')).to_contain_text('向量生成')
            assert page.locator('.file-item details').evaluate_all('(items) => items.every(item => item.open)')
            assert len(uploaded) == 2
            assert ('task-1', 40) in calls and ('task-1', 41) in calls
            output = ROOT / '.dev-services'
            output.mkdir(exist_ok=True)
            page.screenshot(path=str(output / 'import-logs-desktop.png'), full_page=True)
            page.set_viewport_size({'width': 390, 'height': 844})
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
            page.screenshot(path=str(output / 'import-logs-mobile.png'), full_page=True)
            assert not errors, errors
            print('PASS: live incremental logs, deduplication, filters, manual scroll, failure logs, safe text, desktop/mobile layout')
        finally:
            browser.close()


if __name__ == '__main__':
    run()
