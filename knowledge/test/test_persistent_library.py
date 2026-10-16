"""Persistent document scopes, storage, publish failures and question-import isolation."""
import copy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from knowledge.services import document_library_service as service
from knowledge.processor.import_process import main_graph
from knowledge.processor.import_process.state import create_default_state
from knowledge.processor.import_process.nodes.kg_graph_node import KnowLedgeGraphNode


class Rows(list):
    def sort(self, *_args):
        return self


class Store:
    def __init__(self):
        self.rows = []

    def create_index(self, *_args):
        pass

    def insert_one(self, row):
        self.rows.append(copy.deepcopy(row))

    def find(self, query):
        return Rows(copy.deepcopy(row) for row in self.rows if all(
            row.get(key) in value['$in'] if isinstance(value, dict) else row.get(key) == value
            for key, value in query.items()))

    def update_one(self, query, update):
        for row in self.rows:
            if self.matches(row, query):
                row.update(copy.deepcopy(update['$set']))
                return SimpleNamespace(matched_count=1)
        return SimpleNamespace(matched_count=0)

    @staticmethod
    def matches(row, query):
        return all((row.get(key) != value['$ne'] if '$ne' in value else row.get(key) in value['$in'])
                   if isinstance(value, dict) else row.get(key) == value for key, value in query.items())

    def find_one_and_update(self, query, update, **_kwargs):
        for row in self.rows:
            if self.matches(row, query):
                row.update(copy.deepcopy(update['$set']))
                return copy.deepcopy(row)
        return None

    def delete_one(self, query):
        self.rows = [row for row in self.rows if not self.matches(row, query)]


class PersistentLibraryTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.addCleanup(patch.stopall)
        patch.dict('os.environ', {'WRONG_ENTRY_MANIFEST_PATH': str(Path(directory.name) / 'manifest.sqlite3')}).start()
        self.store = Store()
        patch.object(service, 'collection', return_value=self.store).start()

    def test_server_metadata_is_owned_and_hides_internal_graph_namespace(self):
        row = service.create_library('alice', '同名资料')
        other = service.create_library('bob', '同名资料')
        self.assertNotEqual(row['item_name'], other['item_name'])
        self.assertEqual([item['id'] for item in service.list_libraries('alice')], [row['id']])
        self.assertEqual(service.list_libraries('bob', [row['id']]), [])
        with self.assertRaises(KeyError):
            service.update_library('bob', row['id'], {'archived': True})
        public = service.public_library(row)
        self.assertNotIn('content', public)
        self.assertNotIn('item_name', public)
        self.assertNotIn('user_id', public)

    def test_original_markdown_and_images_are_saved_in_minio_with_private_prefix(self):
        with TemporaryDirectory() as folder, patch.object(service, 'get_minio_client') as factory, \
                patch.dict('os.environ', MINIO_BUCKET_NAME='test-documents'):
            root = Path(folder)
            (root / 'figure.png').write_bytes(b'PNG fixture')
            source = root / 'lecture.md'
            source.write_text('# 公式\n![图](figure.png)', encoding='utf-8')
            state = {'import_file_path': str(source), 'md_path': str(source), 'storage_prefix': 'knowledge/alice/book/version/'}
            result = service.store_document_assets(state)
            keys = [call.args[1] for call in factory.return_value.fput_object.call_args_list]
            self.assertIn('knowledge/alice/book/version/source.md', keys)
            self.assertIn('knowledge/alice/book/version/document.md', keys)
            self.assertTrue(any('/assets/' in key for key in keys))
            self.assertIn('minio://test-documents/knowledge/alice/book/version/assets/', result['md_content'])
            source.write_text('![图](../outside.png)', encoding='utf-8')
            with self.assertRaises(ValueError):
                service.store_document_assets(state)

    def test_private_documents_enter_graph_but_question_indexes_do_not(self):
        self.assertEqual(main_graph.import_finish_router(create_default_state(
            user_id='alice', source_type='document', persistent_document=True)), 'kg_node')
        self.assertEqual(main_graph.import_finish_router(create_default_state(
            user_id='alice', source_type='wrong_entry')), main_graph.END)

    def test_partial_graph_failure_cannot_be_published_as_complete(self):
        node = KnowLedgeGraphNode()
        def process(stats, *_args, **_kwargs):
            stats.failed_chunks = 1
        with patch.object(node, '_validate_get_inputs', return_value=([{'chunk_id': 1}], 'knowledge:scope')), \
                patch.object(node, '_clean_exist_double_data'), \
                patch.object(node, '_process_chunks_concurrently', side_effect=process), \
                patch('knowledge.processor.import_process.nodes.kg_graph_node.get_milvus_client'), \
                patch('knowledge.processor.import_process.nodes.kg_graph_node.get_neo4j_driver'):
            with self.assertRaises(Exception):
                node.process({'persistent_document': True, 'user_id': 'alice', 'kb_id': 'book'})

    def test_empty_entities_preserve_source_chunk_without_fabricating_knowledge(self):
        node = KnowLedgeGraphNode()
        with patch.object(node, '_extract_graph_with_retry', return_value='{"entities":[],"relations":[]}'), \
                patch.object(node._milvus_writer, 'insert') as vector, \
                patch.object(node._neo4j_writer, 'insert') as graph:
            self.assertEqual(node._process_single_chunk('1', 'knowledge:scope', '目录', MagicMock(), MagicMock()), (0, 0))
        vector.assert_not_called()
        self.assertEqual(graph.call_args.args[1:4], ([], [], '1'))

    def test_malformed_json_is_retried_and_invalid_error_constructor_is_removed(self):
        node = KnowLedgeGraphNode()
        model = MagicMock()
        model.invoke.side_effect = [SimpleNamespace(content='{"entities":'),
                                   SimpleNamespace(content='{"entities":[],"relations":[]}')]
        with patch('knowledge.processor.import_process.nodes.kg_graph_node.get_llm_client', return_value=model), \
                patch('knowledge.processor.import_process.nodes.kg_graph_node.time.sleep'):
            self.assertIn('entities', node._extract_graph_with_retry('目录'))
        self.assertEqual(model.invoke.call_count, 2)
        with self.assertRaisesRegex(ValueError, 'JSON'):
            node._parse_and_clean('{')

    def test_failed_task_keeps_error_status_and_never_exposes_a_ready_library(self):
        row = service.create_library('alice', 'Lecture', source={'format': 'md'})
        temporary = TemporaryDirectory()
        source = Path(temporary.name) / 'lecture.md'
        source.write_text('# Lecture', encoding='utf-8')
        with patch.object(main_graph.kb_import__graph_app, 'stream', side_effect=RuntimeError('MinIO failed')):
            service.import_document('alice', row, temporary, source)
        self.assertEqual(service.list_libraries('alice')[0]['status'], 'failed')
        self.assertEqual(service.list_libraries('alice', ready_only=True), [])
        self.assertFalse(source.exists())

    def test_successful_document_import_generates_summary_without_failing_if_unavailable(self):
        for unavailable in (False, True):
            row = service.create_library('alice', 'Lecture', source={'format': 'md'})
            temporary = TemporaryDirectory()
            source = Path(temporary.name) / 'lecture.md'
            source.write_text('# 分式方程', encoding='utf-8')
            final = {'md_content': '# 分式方程', 'chunks': [1], 'source_object': 'obj',
                     'graph_stats': {'entities': 1, 'relations': 0}}
            model = MagicMock()
            model.invoke.return_value = SimpleNamespace(content='{"description":"介绍分式方程及其解法。"}')
            if unavailable:
                model.invoke.side_effect = RuntimeError('model unavailable')
            with patch.object(main_graph.kb_import__graph_app, 'stream', return_value=[{'kg_node': final}]), \
                    patch('knowledge.utils.llm_client_util.get_llm_client', return_value=model):
                service.import_document('alice', row, temporary, source)
            actual = service.owned_library('alice', row['id'])
            self.assertEqual(actual['status'], 'ready')
            self.assertEqual(bool(actual['description']), not unavailable)
            self.assertTrue(actual['description_document_excerpt'])

    def test_manual_edit_changes_description_source_but_archiving_preserves_it(self):
        row = service.create_library('alice', 'Lecture')
        self.store.update_one({'id': row['id']}, {'$set': {'description': '自动简介', 'description_auto': True}})
        service.update_library('alice', row['id'], {'name': 'Lecture', 'description': '自动简介', 'archived': True})
        self.assertTrue(service.owned_library('alice', row['id'])['description_auto'])
        service.update_library('alice', row['id'], {'description': '手动简介'})
        self.assertFalse(service.owned_library('alice', row['id'])['description_auto'])

    def test_minio_urls_cannot_sign_objects_outside_current_library(self):
        with patch.object(service, 'get_minio_client') as factory, patch.dict('os.environ', MINIO_BUCKET_NAME='documents'):
            factory.return_value.presigned_get_object.return_value = 'https://signed.local/own-image'
            content = '![own](minio://documents/knowledge/alice/book/image.png) ![other](minio://documents/knowledge/bob/secret.png)'
            result = service.resolve_asset_urls(content, 'knowledge/alice/book/')
            self.assertIn('https://signed.local/own-image', result)
            self.assertIn('minio://documents/knowledge/bob/secret.png', result)
            factory.return_value.presigned_get_object.assert_called_once_with('documents', 'knowledge/alice/book/image.png')

    def test_resume_keeps_completed_graph_chunks_and_processes_only_missing_ids(self):
        node = KnowLedgeGraphNode()
        state = create_default_state(persistent_document=True, resume_graph=True, user_id='alice', kb_id='book',
            item_name='knowledge:scope', chunks=[{'chunk_id': 1, 'content': 'first'}, {'chunk_id': 2, 'content': 'second'}])
        processed = []
        def finish(stats, chunks, *_args, **_kwargs):
            processed.extend(chunk['chunk_id'] for chunk in chunks)
            stats.processed_chunks += len(chunks)
        with patch.object(node._neo4j_writer, 'completed_chunks', return_value={'1'}), \
                patch.object(node._neo4j_writer, 'counts', return_value=(2, 1)), \
                patch.object(node, '_process_chunks_concurrently', side_effect=finish), \
                patch.object(node, '_clean_exist_double_data') as clear, \
                patch('knowledge.processor.import_process.nodes.kg_graph_node.get_milvus_client'), \
                patch('knowledge.processor.import_process.nodes.kg_graph_node.get_neo4j_driver'):
            result = node.process(state)
        clear.assert_not_called()
        self.assertEqual(processed, ['2'])
        self.assertEqual(result['graph_stats'], {'entities': 2, 'relations': 1})

    def test_cancel_and_delete_require_owner_and_do_not_touch_other_libraries(self):
        row = service.create_library('alice', 'Book', source={'format': 'md'})
        with patch.object(service, 'cleanup_library_resources') as cleanup:
            with self.assertRaises(KeyError):
                service.request_library_action('bob', row['id'], delete=True)
            service.finish_requested_action('bob', row['id'])
            cleanup.assert_not_called()
        self.assertEqual(service.owned_library('alice', row['id'])['status'], 'processing')

    def test_cancel_waits_for_import_to_drain_then_cleans_without_late_ready(self):
        row = service.create_library('alice', 'Book', source={'format': 'md'})
        temporary = TemporaryDirectory()
        source = Path(temporary.name) / 'book.md'
        source.write_text('fixture', encoding='utf-8')
        def stream(_state, *, config):
            self.assertEqual(config['metadata']['task_id'], row['id'])
            service.request_library_action('alice', row['id'])
            service.finish_requested_action('alice', row['id'])
            cleanup.assert_not_called()  # Never clean while a writer is still running.
            yield {'kg_node': {'md_content': 'fixture', 'chunks': [1], 'source_object': 'obj',
                               'graph_stats': {'entities': 1, 'relations': 1}}}
        with patch.object(service, 'cleanup_library_resources') as cleanup, \
                patch.object(main_graph.kb_import__graph_app, 'stream', side_effect=stream):
            service.import_document('alice', row, temporary, source)
        cleanup.assert_called_once()
        self.assertEqual(service.owned_library('alice', row['id'])['status'], 'cancelled')
        self.assertFalse(source.exists())

    def test_delete_during_import_removes_metadata_only_after_all_writes_stop(self):
        row = service.create_library('alice', 'Book', source={'format': 'md'})
        temporary = TemporaryDirectory()
        source = Path(temporary.name) / 'book.md'
        source.write_text('fixture', encoding='utf-8')
        service.request_library_action('alice', row['id'], delete=True)
        with patch.object(service, 'cleanup_library_resources') as cleanup, \
                patch.object(main_graph.kb_import__graph_app, 'stream') as graph:
            service.import_document('alice', row, temporary, source)
        graph.assert_not_called()
        cleanup.assert_called_once()
        self.assertTrue(cleanup.call_args.kwargs['delete'])
        self.assertEqual(service.list_libraries('alice'), [])

    def test_delete_failure_retains_metadata_and_can_be_retried(self):
        row = service.create_library('alice', 'Book')
        service.request_library_action('alice', row['id'], delete=True)
        with patch.object(service, 'cleanup_library_resources', side_effect=RuntimeError('storage unavailable')):
            service.finish_requested_action('alice', row['id'])
        self.assertEqual(service.owned_library('alice', row['id'])['status'], 'delete_failed')
        with patch.object(service, 'cleanup_library_resources'):
            service.request_library_action('alice', row['id'], delete=True)
            service.finish_requested_action('alice', row['id'])
        self.assertEqual(service.list_libraries('alice'), [])

    def test_delete_upgrading_cancellation_is_not_lost_during_cleanup(self):
        row = service.create_library('alice', 'Book')
        self.store.update_one({'id': row['id']}, {'$set': {'status': 'uploading'}})
        service.request_library_action('alice', row['id'])
        def clean(_owner, _row, delete=False):
            if not delete:
                service.request_library_action('alice', row['id'], delete=True)
        with patch.object(service, 'cleanup_library_resources', side_effect=clean) as cleanup:
            service.finish_requested_action('alice', row['id'])
        self.assertEqual(cleanup.call_count, 2)
        self.assertEqual(service.list_libraries('alice'), [])

    def test_cleanup_uses_exact_namespaces_and_keeps_other_objects(self):
        row = service.create_library('alice', 'Book', source={'format': 'md'})
        vector, driver, storage = MagicMock(), MagicMock(), MagicMock()
        storage.list_objects.return_value = [SimpleNamespace(object_name=row['storage_prefix']+'document.md')]
        config = SimpleNamespace(chunks_collection='chunks', entity_name_collection='entities',
                                 wrong_entries_collection='wrong', neo4j_database='neo4j')
        with patch('knowledge.utils.milvus_util.get_milvus_client', return_value=vector), \
                patch('knowledge.utils.neo4j_util.get_neo4j_driver', return_value=driver), \
                patch('knowledge.processor.import_process.config.get_config', return_value=config), \
                patch.object(service, 'get_minio_client', return_value=storage), \
                patch.dict('os.environ', MINIO_BUCKET_NAME='test-documents'):
            service.cleanup_library_resources('alice', row, delete=True)
            calls = vector.delete.call_args_list
            self.assertEqual(len(calls), 3)
            self.assertIn(row['item_name'], calls[0].kwargs['filter'])
            self.assertIn('user_id == "alice"', calls[-1].kwargs['filter'])
            self.assertIn(row['id'], calls[-1].kwargs['filter'])
            storage.remove_object.assert_called_once_with('test-documents', row['storage_prefix']+'document.md')
            vector.drop_collection.assert_not_called()
            with self.assertRaises(ValueError):
                service.cleanup_library_resources('bob', row, delete=True)
            with self.assertRaises(ValueError):
                service.cleanup_library_resources('alice', {**row, 'storage_prefix': 'knowledge/'}, delete=True)

    def test_graph_cancel_skips_late_results_and_never_writes_them(self):
        row = service.create_library('alice', 'Book', source={'format': 'md'})
        node = KnowLedgeGraphNode()
        def extract(_content):
            service.request_library_action('alice', row['id'])
            return '{"entities":[],"relations":[]}'
        with service.import_cancellation_context('alice', row['id']), \
                patch.object(node, '_extract_graph_with_retry', side_effect=extract), \
                patch.object(node._milvus_writer, 'insert') as vector, \
                patch.object(node._neo4j_writer, 'insert') as graph:
            with self.assertRaises(service.DocumentImportCancelled):
                node._process_single_chunk('1', row['item_name'], 'test', MagicMock(), MagicMock())
        vector.assert_not_called()
        graph.assert_not_called()

    def test_mineru_cancellation_terminates_the_owned_process(self):
        import subprocess
        from knowledge.services import pdf_question_import as parser
        with TemporaryDirectory() as folder:
            process = MagicMock(pid=12345)
            process.wait.side_effect = [subprocess.TimeoutExpired('mineru', .5), 0]
            checks = iter([None, None, service.DocumentImportCancelled('cancel')])
            def check():
                result = next(checks)
                if result:
                    raise result
            with patch.object(parser.Path, 'is_file', return_value=True), \
                    patch.object(parser.subprocess, 'Popen', return_value=process), \
                    patch.object(parser.subprocess, 'run') as kill:
                with self.assertRaises(service.DocumentImportCancelled):
                    parser.run_mineru(Path(folder)/'book.pdf', Path(folder)/'output', cancel_check=check)
                if parser.os.name == 'nt':
                    self.assertEqual(kill.call_args.args[0], ['taskkill', '/PID', '12345', '/T', '/F'])
                else:
                    process.terminate.assert_called_once()

    def test_reservation_cancel_rejects_late_upload_and_foreign_delete(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from knowledge.api import document_library_router as api
        app = FastAPI()
        app.include_router(api.router)
        with TestClient(app) as client:
            self.assertEqual(client.post('/knowledge/libraries/import/reserve', json={'name': 'Book'}).status_code, 401)
            with patch.object(api, 'verified_owner', return_value='alice'):
                reserved = client.post('/knowledge/libraries/import/reserve', json={'name': 'Book'})
                self.assertEqual(reserved.status_code, 201, reserved.text)
                ident = reserved.json()['id']
                self.assertEqual(reserved.json()['status'], 'uploading')
                self.assertEqual(client.post(f'/knowledge/libraries/{ident}/cancel').status_code, 202)
                self.assertEqual(service.owned_library('alice', ident)['status'], 'cancelled')
                response = client.post(f'/knowledge/libraries/{ident}/import', files={'file': ('book.md', b'# fixture')})
                self.assertEqual(response.status_code, 409)
            with patch.object(api, 'verified_owner', return_value='bob'), \
                    patch.object(service, 'cleanup_library_resources') as cleanup:
                self.assertEqual(client.delete(f'/knowledge/libraries/{ident}').status_code, 404)
                cleanup.assert_not_called()
            with patch.object(api, 'verified_owner', return_value='alice'), \
                    patch.object(service, 'cleanup_library_resources') as cleanup:
                self.assertEqual(client.delete(f'/knowledge/libraries/{ident}').status_code, 202)
                cleanup.assert_called_once()
                self.assertEqual(service.list_libraries('alice'), [])


if __name__ == '__main__':
    unittest.main()
