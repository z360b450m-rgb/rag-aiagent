import unittest
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch
from types import SimpleNamespace
import httpx
from fastapi.testclient import TestClient
from knowledge.api import notebook_index_router as router
from knowledge.api.query_router import create_app
from knowledge.processor.import_process.nodes import import_milvus_node


class NotebookIndexTests(unittest.TestCase):
    kb = '12345678-1234-4234-8234-123456789abc'

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        env = patch.dict('os.environ', {'WRONG_ENTRY_MANIFEST_PATH': str(Path(temp.name) / 'manifest.sqlite3')})
        env.start()
        self.addCleanup(env.stop)

    def payload(self, operation='delete'):
        return {'operation': operation, 'kb_id': self.kb, 'notebook_id': 'book', 'entry_id': 'a'}

    def test_no_login_and_foreign_entry_are_rejected(self):
        with TestClient(create_app()) as client:
            self.assertEqual(client.post('/index/wrong-entry', json=self.payload()).status_code, 401)
            with patch.object(router, 'verified_owner', return_value='alice'):
                body = self.payload('upsert')
                body['entry'] = {'id': 'a', 'notebook_id': 'book', 'user_id': 'bob'}
                self.assertEqual(client.post('/index/wrong-entry', json=body).status_code, 422)

    def test_deletion_limits_user_library_notebook_and_entry(self):
        client = MagicMock()
        config = SimpleNamespace(wrong_entries_collection='wrong', chunks_collection='docs')
        with patch('knowledge.utils.milvus_util.get_milvus_client', return_value=client), \
                patch('knowledge.processor.import_process.config.get_config', return_value=config):
            router.delete_entry_index('alice', self.kb, 'book', 'a')
        expression = client.delete.call_args.kwargs['filter']
        for text in ('user_id == "alice"', f'kb_id == "{self.kb}"', 'notebook_id == "book"', 'entry_id == "a"'):
            self.assertIn(text, expression)
        client.drop_collection.assert_not_called()

    def test_replacement_does_not_clear_another_library(self):
        node = import_milvus_node.ImportMilvusNode()
        client = MagicMock()
        node._clear_old_entry_chunks(client, 'wrong', [{'user_id': 'alice', 'entry_id': 'a',
            'kb_id': self.kb, 'notebook_id': 'book', 'chunk_id': 99}])
        expression = client.delete.call_args.kwargs['filter']
        self.assertIn(f'kb_id == "{self.kb}"', expression)
        self.assertIn('notebook_id == "book"', expression)
        self.assertIn('chunk_id not in [99]', expression)

    def test_partial_insert_does_not_claim_success(self):
        client = MagicMock()
        client.insert.return_value = {'insert_count': 1, 'ids': [1]}
        with self.assertRaises(Exception):
            import_milvus_node._MilvusInserter(client, 'wrong').insert([{}, {}])

    def test_protobuf_primary_keys_are_accepted(self):
        client = MagicMock()
        client.insert.return_value = {'insert_count': 1, 'ids': (42,)}
        result = import_milvus_node._MilvusInserter(client, 'wrong').insert([{}])
        self.assertEqual(result[0]['chunk_id'], 42)

    def test_legacy_write_does_not_delete_named_libraries(self):
        client = MagicMock()
        import_milvus_node.ImportMilvusNode()._clear_old_entry_chunks(client, 'wrong',
            [{'user_id': 'alice', 'entry_id': 'a', 'chunk_id': 42}])
        self.assertIn('kb_id == ""', client.delete.call_args.kwargs['filter'])

    def test_query_scope_contains_selected_libraries(self):
        from knowledge.processor.query_process.node import wrong_entry_search_node as search
        from knowledge.processor.query_process.state import create_default_state
        with patch.object(search, 'get_bge_m3_embedding_model', return_value=MagicMock()), \
                patch.object(search, 'get_milvus_client', return_value=MagicMock()), \
                patch.object(search, 'generate_hybrid_embeddings', return_value={'dense': [[.1]], 'sparse': [{1: .2}]}), \
                patch.object(search, 'create_hybrid_search_requests', return_value=[]) as requests, \
                patch.object(search, 'execute_hybrid_search_query', return_value=[[]]):
            search.WrongEntrySearchNode().process(create_default_state(
                original_query='讲解方程错题', user_id='alice', kb_ids=[self.kb], notebook_ids=['book']))
        expression = requests.call_args.kwargs['expr']
        self.assertIn('user_id == "alice"', expression)
        self.assertIn(f'kb_id in ["{self.kb}"]', expression)
        self.assertIn('notebook_id in ["book"]', expression)

    def test_answer_context_uses_original_entry_links(self):
        from knowledge.processor.query_process.node.answer_output_node import AnswerOutputNode
        docs = [{'source_type': 'wrong_entry', 'notebook_id': '数学/本', 'entry_id': '题 1',
                 'content': '原始题干', 'url': 'https://example.test/stale'},
                {'source_type': 'document', 'content': '教学资料', 'url': 'https://example.test/doc'}]
        context, _ = AnswerOutputNode()._format_reranked_docs(docs, 12000)
        self.assertIn('[url=#/notebooks/%E6%95%B0%E5%AD%A6%2F%E6%9C%AC/entries/%E9%A2%98%201]', context)
        self.assertIn('[url=https://example.test/doc]', context)
        self.assertNotIn('https://example.test/stale', context)
        self.assertEqual(docs[0]['url'], 'https://example.test/stale')

    def test_authentication_uses_fixed_business_server(self):
        client_class = httpx.Client
        requests = []
        def transport(request):
            requests.append(request)
            return httpx.Response(200, json={'id': 'alice'})
        with patch.object(router.httpx, 'Client', side_effect=lambda **kwargs:
                          client_class(transport=httpx.MockTransport(transport), **kwargs)):
            self.assertEqual(router.verified_owner('Bearer login-token'), 'alice')
        self.assertEqual(requests[0].url.path, '/api/users/me')
        self.assertEqual(requests[0].headers['authorization'], 'Bearer login-token')


if __name__ == '__main__':
    unittest.main()
