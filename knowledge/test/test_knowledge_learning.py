"""无错题时的知识库学习、对话检索和范围隔离回归。"""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from knowledge.processor.query_process import main_graph
from knowledge.processor.query_process.state import create_default_state
from knowledge.processor.query_process.node.request_parse_node import RequestPlan
from knowledge.processor.query_process.node.scope_resolve_node import ScopeResolveNode
from knowledge.processor.query_process.node.dispatch_node import DispatchNode
from knowledge.processor.query_process.node import knowledge_learn_node as module
from knowledge.processor.query_process.node import request_parse_node, scope_resolve_node, answer_output_node, rerank_node
from knowledge.processor.query_process.exceptions import SearchError
from knowledge.processor.import_process import main_graph as import_graph
from knowledge.processor.import_process.nodes import document_spliter_node, item_name_recognition_node
from knowledge.processor.import_process.state import create_default_state as import_state
from knowledge.api import import_router, notebook_index_router
from knowledge.core.deps import get_import_file_service
from knowledge.utils.document_scope_util import document_scope_filter
from knowledge.services import document_library_service
from knowledge.processor.query_process.node import vector_search_node


KB = '12345678-1234-4234-8234-123456789abc'


class KnowledgeLearningTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(patch.stopall)
        self.model = MagicMock()
        self.model.invoke.return_value = SimpleNamespace(content=json.dumps(RequestPlan(
            action='learn', target='document', is_followup=True,
            query='根据刚才讨论的分式方程增根和分母不为零的疑问，查找知识库中的相关知识点并讲解',
        ).model_dump(), ensure_ascii=False))
        patch.object(request_parse_node, 'get_llm_client', return_value=self.model).start()
        patch.object(request_parse_node, 'load_notebook_catalog', return_value={'items': [], 'indexes': []}).start()
        self.catalog = patch.object(scope_resolve_node, 'load_notebook_catalog').start()
        self.library = {'id': KB, 'name': '分式方程讲义', 'item_name': 'knowledge:alice:book:version'}
        self.libraries = patch.object(module, 'list_libraries', return_value=[self.library]).start()
        patch.object(module, 'get_bge_m3_embedding_model', return_value=MagicMock()).start()
        patch.object(document_library_service, 'list_libraries', return_value=[self.library]).start()
        patch.object(main_graph.HyDeSearchNode, 'process', side_effect=lambda state: state).start()
        patch.object(main_graph.KnowledgeGraphSearchNode, 'process', side_effect=lambda state: state).start()
        patch.object(vector_search_node, 'get_bge_m3_embedding_model', return_value=MagicMock()).start()
        patch.object(vector_search_node, 'get_milvus_client', return_value=MagicMock()).start()
        self.embed = patch.object(vector_search_node, 'generate_hybrid_embeddings', return_value={
            'dense': [[0.1]], 'sparse': [{7: 0.5}]}).start()
        self.requests = patch.object(vector_search_node, 'create_hybrid_search_requests', return_value=[]).start()
        self.search = patch.object(vector_search_node, 'execute_hybrid_search_query', return_value=[[{'entity': {
            'chunk_id': 'doc-1', 'content': '分式方程的解必须使原分母不为零，去分母后应检验增根。',
            'title': '分式方程讲义', 'item_name': '分式方程',
        }}]]).start()

    def state(self, **overrides):
        values = dict(original_query='拿我们的对话去知识库找知识点，带我学习', user_id='alice', kb_ids=[KB],
            task_id='knowledge-learning-test', stats_access_token='Bearer private-token', history_loaded=True,
            history=[{'role': 'user', 'text': '分式方程为什么有增根？'},
                     {'role': 'assistant', 'text': '可以从分母不为零的条件理解。'}])
        values.update(overrides)
        return create_default_state(**values)

    def test_full_graph_with_no_wrong_entries_uses_conversation_and_real_documents(self):
        answer = MagicMock()
        answer.invoke.return_value = SimpleNamespace(content='先学习分式方程的定义域条件。')
        ranker = MagicMock()
        ranker.compute_score.side_effect = lambda sentence_pairs: [1.0] * len(sentence_pairs)
        with patch.object(answer_output_node, 'get_llm_client', return_value=answer), \
                patch.object(answer_output_node, 'save_chat_message') as save, \
                patch.object(rerank_node, 'get_reranker_model', return_value=ranker), \
                patch.object(main_graph.ReviewPlanNode, 'process') as review, \
                patch.object(main_graph.WrongEntrySearchNode, 'process') as wrong, \
                patch.object(main_graph.ItemNameConfirmNode, 'process') as alignment:
            result = main_graph.query_app.invoke(self.state())
        self.assertEqual(result['route'], 'rag')
        self.assertEqual(result['search_scope'], 'document')
        self.assertTrue(result['reranked_docs'])
        self.assertIn('原分母不为零', result['prompt'])
        self.assertIn('分式方程为什么有增根', result['prompt'])
        self.assertIn('分式方程增根', self.embed.call_args.kwargs['embedding_documents'][0])
        context = self.model.invoke.call_args.args[0][1].content
        self.assertIn('分式方程为什么有增根', context)
        self.assertNotIn('private-token', context + result['prompt'] + str(save.call_args))
        self.assertEqual(save.call_args.kwargs['task_context']['task_type'], 'knowledge_learning')
        for dependency in (review, wrong, alignment, self.catalog):
            dependency.assert_not_called()
        expression = self.requests.call_args.kwargs['expr']
        self.assertIn('user_id == "alice"', expression)
        self.assertIn(KB, expression)
        self.assertIn('knowledge:alice:book:version', expression)
        self.assertEqual(self.search.call_args.kwargs['collection_name'], module.KnowledgeLearnNode().config.chunks_collection)

    def test_followup_inherits_document_library_but_changed_selection_wins(self):
        for selected, expected in (([], [KB]), (['other-library'], ['other-library'])):
            state = self.state(kb_ids=selected, current_question={'id': 'old-entry'}, notebook_ids=['old-book'],
                active_context={'target': 'document', 'task_type': 'knowledge_learning', 'kb_ids': [KB]},
                request_plan=RequestPlan(action='learn', target='document', query='继续讲分式方程的增根',
                                         is_followup=True).model_dump())
            ScopeResolveNode().process(state)
            DispatchNode().process(state)
            self.assertEqual(state['kb_ids'], expected)
            self.assertEqual(state['notebook_ids'], [])
            self.assertIsNone(state['current_question'])
            self.assertEqual(state['route'], 'rag')
        self.catalog.assert_not_called()

    def test_empty_results_and_service_failure_are_distinct(self):
        state = self.state(request_plan=RequestPlan(action='learn', target='document', query='学习增根').model_dump())
        self.libraries.return_value = []
        result = module.KnowledgeLearnNode().process(state)
        self.assertIn('尚无可检索的资料', result['answer'])
        self.assertNotIn('错题', result['answer'])
        self.libraries.side_effect = RuntimeError('offline')
        with self.assertRaises(RuntimeError):
            module.KnowledgeLearnNode().process(state)

    def test_learning_followup_keeps_budget_and_new_scope_clears_it(self):
        for selected, expected in (([KB], {'minutes': 10, 'limit': 2}), (['other'], {'limit': 2})):
            state = self.state(kb_ids=selected,
                active_context={'target': 'document', 'task_type': 'knowledge_learning', 'kb_ids': [KB],
                                'learning_options': {'minutes': 10, 'limit': 3}},
                request_plan=RequestPlan(action='learn', target='document', query='减少为两个知识点',
                                         is_followup=True, review={'limit': 2}).model_dump())
            ScopeResolveNode().process(state)
            self.assertEqual(state['request_plan']['review'], expected)
            self.assertEqual(state['task_context']['learning_options'], expected)

    def test_no_results_graph_returns_without_inventing_a_lesson(self):
        self.search.return_value = [[]]
        with patch.object(answer_output_node, 'save_chat_message'), \
                patch.object(answer_output_node, 'get_llm_client') as generate:
            result = main_graph.query_app.invoke(self.state())
        self.assertIn('没有在当前知识库资料中检索到', result['answer'])
        generate.assert_not_called()

    def test_scope_filter_cannot_read_other_users_or_widen_selected_library(self):
        self.assertEqual(document_scope_filter({'user_id': 'alice'}), 'user_id in ["alice", ""]')
        self.assertEqual(document_scope_filter({}), 'user_id in [""]')
        expression = document_scope_filter({'user_id': 'a"b', 'kb_ids': [KB]})
        self.assertIn('user_id == "a\\"b"', expression)
        self.assertNotIn('user_id in', expression)
        with self.assertRaises(ValueError):
            document_scope_filter({'kb_ids': [KB]})

    def test_document_learning_does_not_accept_due_or_wrong_entry_numbers(self):
        for review in ({'scope': 'due'}, {'question_number': 1}):
            with self.assertRaises(ValueError):
                RequestPlan(action='learn', target='document', query='学习知识库', is_followup=True, review=review)
        for action in ('statistics', 'list', 'review_plan'):
            with self.assertRaises(ValueError):
                RequestPlan(action=action, target='document', query='学习知识库')


class DocumentImportScopeTests(unittest.TestCase):
    def test_selected_library_upload_requires_login_before_saving(self):
        service = MagicMock()
        app = import_router.create_app()
        app.dependency_overrides[get_import_file_service] = lambda: service
        with TestClient(app) as client:
            response = client.post('/upload', data={'kb_id': KB}, files={'file': ('lesson.md', b'# Lesson')})
        self.assertEqual(response.status_code, 401)
        service.process_upload_file.assert_not_called()

    def test_upload_passes_verified_owner_and_library_to_import(self):
        service = MagicMock()
        service.process_upload_file.return_value = ('task', 'folder', 'lesson.md')
        app = import_router.create_app()
        app.dependency_overrides[get_import_file_service] = lambda: service
        with TestClient(app) as client, patch.object(notebook_index_router, 'verified_owner', return_value='alice') as owner:
            response = client.post('/upload', data={'kb_id': KB}, files={'file': ('lesson.md', b'# Lesson')},
                                   headers={'Authorization': 'Bearer private-token'})
        self.assertEqual(response.status_code, 200, response.text)
        owner.assert_called_once_with('Bearer private-token')
        service.run_import_graph.assert_called_once_with('task', 'folder', 'lesson.md', user_id='alice', kb_id=KB)

    def test_split_preserves_scope_and_private_docs_skip_shared_indexes(self):
        state = import_state(source_type='document', user_id='alice', kb_id=KB,
                             file_title='方程讲义', md_content='# 分式方程\n检验增根。')
        node = document_spliter_node.DocumentSplitNode()
        with patch.object(node, '_backup_chunks'):
            node.process(state)
        self.assertTrue(state['chunks'])
        self.assertEqual(state['chunks'][0]['user_id'], 'alice')
        self.assertEqual(state['chunks'][0]['kb_id'], KB)
        self.assertEqual(import_graph.import_finish_router(state), import_graph.END)
        recognition = item_name_recognition_node.ItemNameRecognitionNode()
        with patch.object(recognition, '_recognition_item_name_by_llm', return_value='分式方程'), \
                patch.object(recognition, '_embedding_item_name', return_value=([0.1], {1: 1})), \
                patch.object(recognition, '_save_to_milvus') as save:
            recognition.process(state)
        save.assert_not_called()
        self.assertEqual(state['chunks'][0]['item_name'], '分式方程')


if __name__ == '__main__':
    unittest.main()
