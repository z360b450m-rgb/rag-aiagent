"""统计节点的HTTP协议、登录与白名单验证，不调用真实模型。"""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx

from knowledge.processor.query_process.node import stats_node, llm_node, answer_output_node, history_load_node
from knowledge.processor.query_process import main_graph
from knowledge.processor.query_process.state import create_default_state
from knowledge.utils import sse_util


class StatsNodeTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(patch.stopall)
        self.planner = MagicMock()
        self.planner.invoke.return_value = SimpleNamespace(content=json.dumps({'kind': 'overview'}))
        patch.object(stats_node, 'get_llm_client', return_value=self.planner).start()
        self.requests = []
        self.response = httpx.Response(200, json={'source': 'mysql', 'entry_count': 3})
        def transport(request):
            self.requests.append(request)
            return self.response
        client_class = httpx.Client
        patch.object(stats_node.httpx, 'Client', side_effect=lambda **kwargs:
                     client_class(transport=httpx.MockTransport(transport), **kwargs)).start()

    def state(self):
        return create_default_state(original_query='我的错题有多少道', stats_access_token='Bearer test-token')

    def test_result_reaches_prompt_and_token_is_cleared(self):
        result = stats_node.StatsNode().process(self.state())
        self.assertEqual(result['stats_result']['entry_count'], 3)
        self.assertIn('"entry_count": 3', result['prompt'])
        self.assertEqual(result['stats_access_token'], '')
        self.assertNotIn('test-token', result['prompt'])
        self.assertEqual(self.requests[0].headers['authorization'], 'Bearer test-token')
        self.assertNotIn('user_id', json.loads(self.requests[0].content))

    def test_no_login_does_not_call_model_or_database(self):
        result = stats_node.StatsNode().process(create_default_state(original_query='有多少错题'))
        self.assertIn('需要登录', result['answer'])
        self.planner.invoke.assert_not_called()
        self.assertEqual(self.requests, [])

    def test_invalid_plan_and_clarification_do_not_query(self):
        for plan in ({'sql': 'SELECT * FROM users'}, {'user_id': 'another'},
                     {'limit': 1000}, {'clarification': '目前没有考试成绩字段'}):
            self.planner.invoke.return_value = SimpleNamespace(content=json.dumps(plan, ensure_ascii=False))
            result = stats_node.StatsNode().process(self.state())
            self.assertTrue(result['answer'])
        self.assertEqual(self.requests, [])

    def test_expired_login_and_service_errors_do_not_invent_numbers(self):
        for status in (401, 500):
            self.response = httpx.Response(status, json={'detail': 'private failure'})
            result = stats_node.StatsNode().process(self.state())
            self.assertFalse(result['stats_result'])
            self.assertNotIn('private failure', result['answer'])
            self.assertTrue(result['answer'])

    def test_graph_stream_uses_llm_and_unified_final_without_search(self):
        def classify(state):
            state['request_plan'] = {'action': 'statistics', 'target': 'wrong_entry', 'notebook_name': '',
                'query': state['original_query'], 'is_followup': False, 'needs_clarification': False, 'clarification': ''}
            state['route'] = 'stats'
            return state
        model = MagicMock()
        model.stream.return_value = iter([SimpleNamespace(content='共有'), SimpleNamespace(content='3道错题。')])
        patch.object(history_load_node, 'get_recent_messages', return_value=[]).start()
        saved = patch.object(answer_output_node, 'save_chat_message').start()
        patch.object(main_graph.RequestParseNode, 'process', side_effect=classify).start()
        patch.object(llm_node, 'get_llm_client', return_value=model).start()
        for node in (main_graph.WrongEntrySearchNode, main_graph.ItemNameConfirmNode):
            patch.object(node, 'process', side_effect=AssertionError('统计不应搜索')).start()
        task_id = 'stats-stream-test'
        queue = sse_util.create_sse_queue(task_id)
        self.addCleanup(sse_util.remove_sse_queue, task_id)
        state = self.state()
        state.update(task_id=task_id, is_stream=True, user_id='alice')
        result = main_graph.query_app.invoke(state)
        events = []
        while not queue.empty():
            events.append(queue.get_nowait())
        self.assertEqual(result['answer'], '共有3道错题。')
        self.assertEqual([e['data']['delta'] for e in events if e['event'] == 'delta'], ['共有', '3道错题。'])
        self.assertEqual(len([e for e in events if e['event'] == 'final']), 1)
        self.assertEqual(saved.call_count, 2)
        self.assertNotIn('test-token', str(saved.call_args_list))


if __name__ == '__main__':
    unittest.main()
