"""查询分支隔离与个人错题过滤的离线验证。"""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from knowledge.processor.query_process import main_graph
from knowledge.processor.query_process.state import create_default_state
from knowledge.processor.query_process.node import history_load_node, answer_output_node, llm_node
from knowledge.processor.query_process.node import wrong_entry_search_node, rerank_node
from knowledge.utils import task_util, mongo_history_util, sse_util


class QueryBranchTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(patch.stopall)
        patch.object(history_load_node, 'get_recent_messages', return_value=[]).start()
        self.save = patch.object(answer_output_node, 'save_chat_message', return_value='message-id').start()
        self.model = MagicMock()
        self.model.invoke.return_value = SimpleNamespace(content='学习回答')
        patch.object(llm_node, 'get_llm_client', return_value=self.model).start()
        patch.object(answer_output_node, 'get_llm_client', return_value=self.model).start()
        ranker = MagicMock()
        ranker.compute_score.side_effect = lambda sentence_pairs: [1.0] * len(sentence_pairs)
        patch.object(rerank_node, 'get_reranker_model', return_value=ranker).start()
        self.document_search = [patch.object(node, 'process', side_effect=AssertionError('不应搜索资料')).start()
                                for node in (main_graph.ItemNameConfirmNode, main_graph.VectorSearchNode,
                                             main_graph.HyDeSearchNode, main_graph.KnowledgeGraphSearchNode,
                                             main_graph.McpSearchNode)]

    def classify(self, route):
        def process(state):
            personal = bool(state.get('current_question')) or '错题' in state.get('original_query', '')
            target = 'wrong_entry' if route == 'stats' or route == 'rag' and personal else 'document' if route == 'rag' else 'general'
            state['request_plan'] = {'action': 'statistics' if route == 'stats' else 'search' if route == 'rag' else 'chat',
                'target': target, 'notebook_name': '', 'query': state['original_query'],
                'is_followup': False, 'needs_clarification': False, 'clarification': ''}
            state['route'] = route
            state['route_reason'] = '离线测试'
            return state
        patch.object(main_graph.RequestParseNode, 'process', side_effect=process).start()

    def test_chat_generates_once_and_uses_unified_output(self):
        self.classify('chat')
        with patch.object(main_graph.WrongEntrySearchNode, 'process') as wrong_search:
            state = main_graph.query_app.invoke(create_default_state(
                original_query='你好', session_id='chat-session', task_id='chat-task',
            ))
        self.assertEqual(state['answer'], '学习回答')
        self.model.invoke.assert_called_once()
        wrong_search.assert_not_called()
        self.assertEqual(self.save.call_count, 2)
        self.assertEqual(task_util.get_task_result('chat-task', 'answer'), '学习回答')

    def test_stats_does_not_generate_or_search(self):
        self.classify('stats')
        with patch.object(main_graph.WrongEntrySearchNode, 'process') as wrong_search:
            state = main_graph.query_app.invoke(create_default_state(
                original_query='本周错了多少道？', task_id='stats-task',
            ))
        self.assertIn('需要登录', state['answer'])
        self.model.invoke.assert_not_called()
        wrong_search.assert_not_called()

    def test_chat_stream_keeps_summaries_separate_from_answer(self):
        self.classify('chat')
        self.model.stream.return_value = iter([
            SimpleNamespace(content='学习'), SimpleNamespace(content='回答'),
        ])
        task_id = 'chat-summary-task'
        queue = sse_util.create_sse_queue(task_id)
        self.addCleanup(sse_util.remove_sse_queue, task_id)
        result = main_graph.query_app.invoke(create_default_state(
            original_query='你好', task_id=task_id, is_stream=True,
        ))
        events = []
        while not queue.empty():
            events.append(queue.get_nowait())
        summaries = [event['data']['text'] for event in events if event['event'] == 'summary']
        deltas = [event['data']['delta'] for event in events if event['event'] == 'delta']
        finals = [event for event in events if event['event'] == 'final']
        self.assertIn('这个问题进入普通对话分支。', summaries)
        self.assertEqual(''.join(deltas), '学习回答')
        self.assertEqual(result['answer'], '学习回答')
        self.assertEqual(len(finals), 1)
        self.assertEqual(finals[0]['data']['answer'], '学习回答')
        self.assertLess(next(i for i, e in enumerate(events) if e['event'] == 'summary'),
                        next(i for i, e in enumerate(events) if e['event'] == 'delta'))

    def test_summary_does_not_forward_model_reason_or_prompt(self):
        node = main_graph.DispatchNode()
        task_id = 'summary-no-internals'
        queue = sse_util.create_sse_queue(task_id)
        self.addCleanup(sse_util.remove_sse_queue, task_id)
        node._push_summary({
            'task_id': task_id, 'route': 'rag',
            'route_reason': '不应转发的模型解释', 'prompt': '不应转发的提示词',
        }, 'done')
        payload = queue.get_nowait()['data']
        self.assertEqual(set(payload), {'node', 'phase', 'text'})
        self.assertNotIn('不应转发', str(payload))

    def test_personal_search_without_identity_is_stopped(self):
        self.classify('rag')
        with patch.object(main_graph.WrongEntrySearchNode, 'process') as wrong_search:
            state = main_graph.query_app.invoke(create_default_state(
                original_query='讲解我的错题', task_id='no-user-task',
            ))
        self.assertIn('需要登录', state['answer'])
        wrong_search.assert_not_called()
        self.model.invoke.assert_not_called()

    def test_wrong_entry_results_reach_fusion_and_answer(self):
        self.classify('rag')
        def search(state):
            state['embedding_chunks'] = [{'entity': {
                'chunk_id': 1, 'content': '题干：2x+1=5；错误答案：3；正确答案：2',
                'user_id': 'user-1', 'entry_id': 'entry-1',
            }}]
            return state
        with patch.object(main_graph.WrongEntrySearchNode, 'process', side_effect=search):
            state = main_graph.query_app.invoke(create_default_state(
                original_query='讲解这题', current_question={'id': 'entry-1'},
                user_id='user-1', task_id='wrong-task',
            ))
        self.assertEqual(state['search_scope'], 'wrong_entry')
        self.assertTrue(state['reranked_docs'])
        self.assertIn('错误答案', state['prompt'])
        self.assertEqual(self.save.call_args.kwargs['user_id'], 'user-1')


class WrongEntrySearchTests(unittest.TestCase):
    def test_filter_contains_owner_and_selected_entry_without_topic_alignment(self):
        node = wrong_entry_search_node.WrongEntrySearchNode()
        owner = 'user"quoted'
        vectors = {'dense': [[0.1]], 'sparse': [{7: 0.5}]}
        with patch.object(wrong_entry_search_node, 'get_bge_m3_embedding_model', return_value=MagicMock()), \
                patch.object(wrong_entry_search_node, 'get_milvus_client', return_value=MagicMock()), \
                patch.object(wrong_entry_search_node, 'generate_hybrid_embeddings', return_value=vectors), \
                patch.object(wrong_entry_search_node, 'create_hybrid_search_requests', return_value=[]) as requests, \
                patch.object(wrong_entry_search_node, 'execute_hybrid_search_query', return_value=[[]]) as search:
            result = node.process(create_default_state(
                original_query='这题为什么错', user_id=owner, current_question={'id': 'entry-1'},
            ))
        expression = requests.call_args.kwargs['expr']
        self.assertIn('user_id == "user\\"quoted"', expression)
        self.assertIn('entry_id == "entry-1"', expression)
        self.assertNotIn('item_name in', expression)
        self.assertEqual(search.call_args.kwargs['collection_name'], node.config.wrong_entries_collection)
        self.assertEqual(result['embedding_chunks'], [])

    def test_mongo_history_is_scoped_and_anonymous_cannot_read_owned_records(self):
        client = MagicMock()
        client.chat_message.find.return_value.sort.return_value.limit.return_value = []
        with patch.object(mongo_history_util, 'get_history_mongo_tool', return_value=client):
            mongo_history_util.get_recent_messages('same-session', user_id='user-1')
            self.assertEqual(client.chat_message.find.call_args.args[0], {
                'session_id': 'same-session', 'user_id': 'user-1',
            })
            mongo_history_util.get_recent_messages('same-session')
            self.assertEqual(client.chat_message.find.call_args.args[0]['user_id'], {'$exists': False})


if __name__ == '__main__':
    unittest.main()
