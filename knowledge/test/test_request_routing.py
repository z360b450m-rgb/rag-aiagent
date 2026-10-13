"""前置路由、追问范围和入库边界回归。"""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from knowledge.processor.query_process.node.request_parse_node import RequestParseNode, RequestPlan
from knowledge.processor.query_process.node.scope_resolve_node import ScopeResolveNode
from knowledge.processor.query_process.node.dispatch_node import DispatchNode
from knowledge.processor.query_process.node.history_load_node import HistoryLoadNode
from knowledge.processor.query_process.node import request_parse_node, scope_resolve_node, history_load_node
from knowledge.processor.query_process.state import create_default_state
from knowledge.processor.query_process import main_graph
from knowledge.processor.query_process.node import answer_output_node, llm_node
from knowledge.utils import notebook_scope_util
import httpx


KB = '12345678-1234-4234-8234-123456789abc'
OTHER_KB = '87654321-1234-4234-8234-123456789abc'


def plan(**overrides):
    data = dict(action='search', target='wrong_entry', notebook_name='设计展示',
                query='查找设计展示错题本里的长文本题目', is_followup=False,
                needs_clarification=False, clarification='')
    data.update(overrides)
    return RequestPlan(**data).model_dump()


def catalog(count=6):
    return {'items': [{'id': 'book', 'name': '设计展示', 'deleted': False}],
            'indexes': [{'kb_id': KB, 'notebook_id': 'book', 'indexed_count': count}]}


class RequestRoutingTests(unittest.TestCase):
    def state(self, **overrides):
        args = dict(original_query='设计展示里有什么错题值得我注意的', user_id='alice',
                    stats_access_token='Bearer private-token', request_plan=plan(),
                    rewritten_query='查找长文本题目')
        args.update(overrides)
        return create_default_state(**args)

    def resolve(self, state, data=None):
        with patch.object(scope_resolve_node, 'load_notebook_catalog', return_value=data or catalog()):
            return ScopeResolveNode().process(state)

    def test_named_notebook_without_frontend_selection_resolves_indexed_scope(self):
        state = self.resolve(self.state(request_plan=plan(action='overview')))
        DispatchNode().process(state)
        self.assertEqual(state['route'], 'rag')
        self.assertEqual(state['search_scope'], 'wrong_entry')
        self.assertEqual(state['kb_ids'], [KB])
        self.assertEqual(state['notebook_ids'], ['book'])
        self.assertIn('设计展示', state['rewritten_query'])

    def test_followup_inherits_verified_notebook_and_library(self):
        previous = {'target': 'wrong_entry', 'notebook_name': '设计展示',
                    'notebook_ids': ['book'], 'kb_ids': [KB], 'current_question': None}
        state = self.resolve(self.state(active_context=previous,
            request_plan=plan(notebook_name='', is_followup=True)))
        self.assertEqual(state['notebook_ids'], ['book'])
        self.assertEqual(state['kb_ids'], [KB])
        self.assertEqual(state['task_context']['notebook_name'], '设计展示')

    def test_changed_library_does_not_silently_search_previous_scope(self):
        previous = {'target': 'wrong_entry', 'notebook_name': '设计展示',
                    'notebook_ids': ['book'], 'kb_ids': [KB]}
        state = self.resolve(self.state(active_context=previous, kb_ids=[OTHER_KB],
            request_plan=plan(notebook_name='', is_followup=True)))
        DispatchNode().process(state)
        self.assertEqual(state['route'], 'clarify')
        self.assertIn('没有可检索', state['answer'])

    def test_unindexed_notebook_needs_manual_ingestion(self):
        state = self.resolve(self.state(), catalog(0))
        DispatchNode().process(state)
        self.assertEqual(state['route'], 'clarify')
        self.assertIn('执行入库', state['answer'])
        self.assertEqual(state['task_context']['notebook_ids'], ['book'])

    def test_unknown_or_duplicate_name_does_not_fall_back_to_documents(self):
        for data in ({'items': [], 'indexes': []},
                     {'items': catalog()['items'] + [{'id': 'other', 'name': '设计展示'}], 'indexes': catalog()['indexes']}):
            state = self.resolve(self.state(), data)
            DispatchNode().process(state)
            self.assertEqual(state['route'], 'clarify')
            self.assertFalse(state['embedding_chunks'])

    def test_duplicate_name_is_disambiguated_by_selected_library(self):
        data = catalog()
        data['items'].append({'id': 'other', 'name': '设计展示'})
        state = self.resolve(self.state(kb_ids=[KB]), data)
        self.assertEqual(state['notebook_ids'], ['book'])

    def test_catalog_failure_is_not_plain_chat(self):
        with patch.object(scope_resolve_node, 'load_notebook_catalog', side_effect=RuntimeError('offline')):
            state = ScopeResolveNode().process(self.state())
        DispatchNode().process(state)
        self.assertEqual(state['route'], 'clarify')

    def test_new_chat_topic_clears_active_task_without_catalog_lookup(self):
        state = self.state(active_context={'target': 'wrong_entry', 'notebook_ids': ['book']},
            request_plan=plan(action='chat', target='general', notebook_name='', query='帮我写首诗'), kb_ids=[KB])
        with patch.object(scope_resolve_node, 'load_notebook_catalog') as load:
            ScopeResolveNode().process(state)
        DispatchNode().process(state)
        self.assertEqual(state['route'], 'chat')
        self.assertEqual(state['task_context'], {})
        self.assertEqual(state['search_scope'], '')
        load.assert_not_called()

    def test_statistics_can_use_business_data_without_index(self):
        state = self.resolve(self.state(request_plan=plan(action='statistics')), catalog(0))
        DispatchNode().process(state)
        self.assertEqual(state['route'], 'stats')
        self.assertFalse(state['answer'])

    def test_unqualified_statistics_does_not_require_catalog(self):
        state = self.state(request_plan=plan(action='statistics', notebook_name=''))
        with patch.object(scope_resolve_node, 'load_notebook_catalog') as load:
            ScopeResolveNode().process(state)
        DispatchNode().process(state)
        self.assertEqual(state['route'], 'stats')
        load.assert_not_called()

    def test_anonymous_personal_query_cannot_enter_search(self):
        state = self.state(user_id='', stats_access_token='')
        ScopeResolveNode().process(state)
        DispatchNode().process(state)
        self.assertEqual(state['route'], 'clarify')
        self.assertIn('需要登录', state['answer'])

    def test_history_restores_only_latest_saved_task(self):
        for latest in ({'target': 'wrong_entry', 'notebook_ids': ['book']}, {}):
            rows = [{'role': 'assistant', 'task_context': {'target': 'old'}},
                    {'role': 'assistant', 'task_context': latest}]
            with patch.object(history_load_node, 'get_recent_messages', return_value=rows):
                state = HistoryLoadNode().process(self.state(session_id='session'))
            self.assertEqual(state['active_context'], latest)

    def test_parse_sends_no_login_token_and_does_not_dispatch(self):
        model = MagicMock()
        model.invoke.return_value = SimpleNamespace(content=json.dumps(plan(), ensure_ascii=False))
        with patch.object(request_parse_node, 'get_llm_client', return_value=model):
            state = RequestParseNode().process(self.state())
        self.assertEqual(state['request_plan']['target'], 'wrong_entry')
        self.assertEqual(state['route'], '')
        self.assertNotIn('private-token', str(model.invoke.call_args))
        self.assertIn(state['original_query'], model.invoke.call_args.args[0][-1].content)

    def test_invalid_model_ids_and_field_combinations_are_rejected(self):
        for extra in ({'user_id': 'bob'}, {'kb_ids': [OTHER_KB]}, {'notebook_id': 'invented'},
                      {'target': 'document'}, {'action': 'chat'}):
            data = plan()
            data.update(extra)
            with self.assertRaises(ValueError):
                RequestPlan.model_validate(data)

    def test_bad_model_output_retries_then_clarifies(self):
        model = MagicMock()
        model.invoke.return_value = SimpleNamespace(content='not json')
        with patch.object(request_parse_node, 'get_llm_client', return_value=model):
            state = RequestParseNode().process(self.state())
        ScopeResolveNode().process(state)
        DispatchNode().process(state)
        self.assertEqual(model.invoke.call_count, 2)
        self.assertEqual(state['route'], 'clarify')

    def test_clarification_graph_does_not_search_or_generate_and_saves_context(self):
        with patch.object(request_parse_node, 'get_llm_client') as model, \
                patch.object(history_load_node, 'get_recent_messages', return_value=[]), \
                patch.object(answer_output_node, 'save_chat_message') as save, \
                patch.object(main_graph.WrongEntrySearchNode, 'process') as search, \
                patch.object(llm_node, 'get_llm_client') as generate:
            model.return_value.invoke.return_value = SimpleNamespace(content=json.dumps(
                plan(needs_clarification=True, clarification='你指的是哪个错题本？')))
            result = main_graph.query_app.invoke(self.state(session_id='probe', task_id='clarify-probe'))
        self.assertEqual(result['answer'], '你指的是哪个错题本？')
        self.assertEqual(save.call_args.kwargs['task_context'], {})
        search.assert_not_called()
        generate.assert_not_called()

    def test_catalog_uses_fixed_backend_and_forwarded_token(self):
        client_class = httpx.Client
        requests = []
        def transport(request):
            requests.append(request)
            return httpx.Response(200, json=catalog())
        with patch.object(notebook_scope_util.httpx, 'Client', side_effect=lambda **kwargs:
                          client_class(transport=httpx.MockTransport(transport), **kwargs)):
            data = notebook_scope_util.load_notebook_catalog('Bearer login-token')
        self.assertEqual(data['items'][0]['id'], 'book')
        self.assertEqual(requests[0].url.path, '/api/knowledge/notebooks')
        self.assertEqual(requests[0].headers['authorization'], 'Bearer login-token')

    def test_unique_entry_is_saved_for_followup_but_multiple_entries_are_not_selected(self):
        for ids, expected in ((['a', 'a'], {'id': 'a'}), (['a', 'b'], None)):
            state = self.state(session_id='session', answer='answer',
                task_context={'target': 'wrong_entry', 'current_question': None},
                reranked_docs=[{'entry_id': value} for value in ids])
            with patch.object(answer_output_node, 'save_chat_message') as save:
                answer_output_node.AnswerOutputNode()._write_history(state)
            self.assertEqual(save.call_args.kwargs['task_context']['current_question'], expected)

    def test_repeated_notebook_name_keeps_previous_library_subset(self):
        data = catalog()
        data['indexes'].append({'kb_id': OTHER_KB, 'notebook_id': 'book', 'indexed_count': 6})
        previous = {'target': 'wrong_entry', 'notebook_name': '设计展示',
                    'notebook_ids': ['book'], 'kb_ids': [KB]}
        state = self.resolve(self.state(active_context=previous, request_plan=plan(is_followup=True)), data)
        self.assertEqual(state['kb_ids'], [KB])


if __name__ == '__main__':
    unittest.main()
