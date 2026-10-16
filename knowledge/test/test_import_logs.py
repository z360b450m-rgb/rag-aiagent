"""Task isolation, existing node logs, worker logs and the public incremental API."""
from concurrent.futures import ThreadPoolExecutor
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest import TestCase
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient

from knowledge.api.import_router import create_app
from knowledge.core.deps import get_import_file_service
from knowledge.processor.import_process.base import BaseNode
from knowledge.processor.import_process.exceptions import ImportProcessError
from knowledge.processor.import_process.nodes.kg_graph_node import KnowLedgeGraphNode, ProcessingStats
from knowledge.services.import_file_services import ImportFileService
from knowledge.services.task_service import TaskService
from knowledge.utils.import_log_util import append_import_log, get_import_logs, import_log_context
from knowledge.utils.task_util import update_task_status, clear_task


class StepNode(BaseNode):
    name = 'test_step'

    def process(self, state):
        self.log_step('step1', state['message'])
        self.logger.warning('请检查图片')
        if state.get('fail'):
            raise ValueError('图片缺失')
        return state


class ImportLogTests(TestCase):
    def task(self):
        task = str(uuid4())
        self.addCleanup(clear_task, task)
        return task

    def test_node_steps_warnings_failures_and_context_cleanup(self):
        task = self.task()
        node = StepNode()
        with self.assertRaises(ImportProcessError):
            node({'task_id': task, 'message': '读取学习资料', 'fail': True})
        logs = get_import_logs(task)['logs']
        self.assertEqual([row['level'] for row in logs], ['INFO', 'INFO', 'WARNING', 'ERROR'])
        self.assertTrue(all(row['node'] == 'test_step' for row in logs))
        self.assertIn('读取学习资料', logs[1]['message'])
        self.assertIn('图片缺失', logs[-1]['message'])
        node.logger.info('这条日志不属于导入任务')
        self.assertEqual(get_import_logs(task)['logs'], logs)

    def test_simultaneous_tasks_do_not_mix_logs(self):
        tasks = [self.task(), self.task()]
        barrier = Barrier(2)
        def execute(task):
            with import_log_context(task, 'entry'):
                barrier.wait(timeout=5)
                logging.getLogger('import.worker').warning(task)
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(execute, tasks))
        for task in tasks:
            self.assertEqual([row['message'] for row in get_import_logs(task)['logs']], [task])

    def test_knowledge_graph_worker_threads_keep_task_and_node(self):
        task = self.task()
        node = KnowLedgeGraphNode()
        chunks = [{'chunk_id': n, 'item_name': '数学', 'content': '方程'} for n in range(4)]
        def process(chunk_id, *args):
            logging.getLogger('graph.helper').warning('worker %s', chunk_id)
            return 1, 1
        with patch.object(node, '_process_single_chunk', side_effect=process), import_log_context(task, node.name):
            node._process_chunks_concurrently(ProcessingStats(), chunks, None, None)
        logs = get_import_logs(task)['logs']
        self.assertEqual(len([row for row in logs if row['message'].startswith('worker ')]), 4)
        self.assertTrue(all(row['node'] == node.name for row in logs))

    def test_incremental_api_pages_logs_and_preserves_terminal_error(self):
        task = self.task()
        update_task_status(task, 'failed')
        for index in range(205):
            append_import_log(task, 'entry', f'日志 {index}')
        app = create_app()
        with TestClient(app) as client:
            page = client.get(f'/status/{task}').json()
            self.assertEqual(len(page['logs']), 200)
            self.assertTrue(page['has_more_logs'])
            tail = client.get(f'/status/{task}?after={page["log_cursor"]}').json()
            self.assertEqual([row['id'] for row in tail['logs']], [201, 202, 203, 204, 205])
            self.assertFalse(tail['has_more_logs'])
            self.assertEqual(client.get(f'/status/{task}?after=205').json()['logs'], [])
            self.assertEqual(client.get(f'/status/{task}?after=-1').status_code, 422)
            self.assertEqual(client.get('/status/unknown-task').status_code, 404)
            self.assertIn('节点运行日志', client.get('/import').text)

    def test_bounded_logs_report_missing_history(self):
        task = self.task()
        for index in range(2005):
            append_import_log(task, 'entry', str(index))
        page = get_import_logs(task)
        self.assertTrue(page['logs_truncated'])
        self.assertEqual(page['logs'][0]['id'], 6)
        self.assertEqual(page['log_cursor'], 205)

    def test_upload_and_workflow_publish_logs_and_failure_reason(self):
        task = self.task()
        service = ImportFileService(TaskService())
        def fail(state, *, config):
            self.assertEqual(config['metadata']['task_id'], task)
            StepNode()({'task_id': state['task_id'], 'message': '文档切分', 'fail': True})
            yield {}
        with patch('knowledge.services.import_file_services.kb_import__graph_app.stream', side_effect=fail):
            service.run_import_graph(task, '', 'learning.md')
        info = service._task_service.get_task_info(task)
        self.assertEqual(info['status'], 'failed')
        self.assertIn('图片缺失', info['error'])
        self.assertEqual(info['logs'][-1]['level'], 'ERROR')

    def test_upload_endpoint_returns_task_and_logs_without_external_services(self):
        app = create_app()
        service = ImportFileService(TaskService())
        app.dependency_overrides[get_import_file_service] = lambda: service
        with TemporaryDirectory() as temporary, patch.object(service, 'get_data_dir', return_value=temporary), \
                patch.object(service, 'save_upload_file_to_minio'), \
                patch('knowledge.services.import_file_services.kb_import__graph_app.stream', return_value=iter([])), TestClient(app) as client:
            response = client.post('/upload', files={'file': ('教材.md', '# 教材'.encode(), 'text/markdown')})
            self.assertEqual(response.status_code, 200, response.text)
            task = response.json()['task_id']
            self.addCleanup(clear_task, task)
            info = client.get(f'/status/{task}').json()
            self.assertEqual(info['status'], 'completed')
            self.assertEqual(info['done_list'], ['上传文件'])
            self.assertIn('文件上传完成', [row['message'] for row in info['logs']])
            self.assertEqual(info['logs'][-1]['message'], '学习资料导入完成')
            self.assertTrue((Path(temporary) / task / '教材.md').is_file())
