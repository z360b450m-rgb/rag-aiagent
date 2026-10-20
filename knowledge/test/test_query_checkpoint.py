"""查询检查点回归：跨轮恢复、身份隔离、临时状态及凭据边界。"""

import copy
import unittest
from unittest.mock import MagicMock, patch

from bson import ObjectId
from langgraph.checkpoint.memory import InMemorySaver

from knowledge.processor.query_process import main_graph
from knowledge.processor.query_process.node import history_load_node, answer_output_node
from knowledge.services.query_service import QueryService
from knowledge.utils import mongo_history_util, query_checkpoint_util
from knowledge.utils.task_util import get_task_status, get_task_result


class QueryCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(patch.stopall)
        self.saver = InMemorySaver(serde=query_checkpoint_util.QueryCheckpointSerializer())
        self.app = main_graph.create_query_graph(checkpointer=self.saver)
        self.app_getter = patch.object(main_graph, 'get_checkpoint_query_app', return_value=self.app).start()
        self.history = patch.object(history_load_node, 'get_recent_messages', return_value=[]).start()
        patch.object(answer_output_node, 'save_chat_message', return_value='saved-message').start()
        self.seen = []
        self.next_context = {}
        self.next_pending = {}

        def parse(state):
            self.seen.append(copy.deepcopy(state))
            state.update(route='chat', task_context=copy.deepcopy(self.next_context),
                         pending_request=copy.deepcopy(self.next_pending))
            return state

        def answer(state):
            state.update(answer='回答', reranked_docs=[{'content': '本轮检索结果'}])
            return state

        patch.object(main_graph.RequestParseNode, 'process', side_effect=parse).start()
        for cls in (main_graph.ScopeResolveNode, main_graph.ClarificationNode, main_graph.DispatchNode):
            patch.object(cls, 'process', side_effect=lambda state: state).start()
        patch.object(main_graph.LLMNode, 'process', side_effect=answer).start()
        self.service = QueryService()
        self.turn = 0

    def run_turn(self, user='alice', session='session', token='Bearer private-current-token'):
        self.turn += 1
        task_id = f'checkpoint-test-{id(self)}-{self.turn}'
        self.service.run_query_graph(task_id, session, '继续讲解', False,
                                     user_id=user, stats_access_token=token)
        self.assertEqual(get_task_status(task_id), 'completed', get_task_result(task_id, 'error'))
        return self.seen[-1]

    def config(self, user='alice', session='session'):
        return {'configurable': {'thread_id': query_checkpoint_util.query_thread_id(session, user)}}

    def test_restores_task_and_pending_after_recreating_graph(self):
        self.next_context = {'target': 'wrong_entry', 'notebook_ids': ['book-1']}
        self.next_pending = {'kind': 'choose', 'options': [{'label': '第一道题'}]}
        self.run_turn()
        # 模拟进程重新构建图，持久化层仍保留原有检查点。
        self.app_getter.return_value = main_graph.create_query_graph(checkpointer=self.saver)
        self.history.return_value = [{'role': 'assistant', 'task_context': {}, 'pending_request': {}}]
        seen = self.run_turn()
        self.assertEqual(seen['active_context'], self.next_context)
        self.assertEqual(seen['pending_request'], self.next_pending)
        self.assertTrue(seen['checkpoint_loaded'])
        self.assertGreater(len(list(self.app.get_state_history(self.config()))), 2)

    def test_same_session_is_isolated_by_user_and_anonymous_identity(self):
        self.next_context = {'notebook_ids': ['alice-book']}
        self.run_turn()
        for user, session in (('bob', 'session'), ('', 'session'), ('alice', 'another-session')):
            seen = self.run_turn(user=user, session=session)
            self.assertEqual(seen['active_context'], {})
            self.assertFalse(seen['checkpoint_loaded'])

    def test_new_turn_resets_answer_and_retrieval_without_losing_context(self):
        self.next_context = {'target': 'document'}
        self.run_turn()
        seen = self.run_turn()
        self.assertEqual(seen['active_context'], self.next_context)
        self.assertEqual(seen['answer'], '')
        self.assertEqual(seen['reranked_docs'], [])
        self.assertIsNone(seen['current_question'])

    def test_empty_checkpoint_context_does_not_resurrect_legacy_task(self):
        self.run_turn()
        self.history.return_value = [{'role': 'assistant', 'task_context': {'old': True},
                                     'pending_request': {'old': True}}]
        seen = self.run_turn()
        self.assertEqual(seen['active_context'], {})
        self.assertEqual(seen['pending_request'], {})

    def test_legacy_history_bootstraps_first_checkpoint_and_serializes_object_id(self):
        oid = ObjectId()
        self.history.return_value = [{'role': 'assistant', '_id': oid,
                                     'task_context': {'target': 'document'},
                                     'pending_request': {'kind': 'confirm'}}]
        seen = self.run_turn()
        self.assertEqual(seen['active_context'], {'target': 'document'})
        self.assertEqual(seen['pending_request'], {'kind': 'confirm'})
        stored = self.app.get_state(self.config()).values
        self.assertEqual(stored['history'][0]['_id'], str(oid))

    def test_current_credential_reaches_nodes_but_never_checkpoint_or_pending_writes(self):
        seen = self.run_turn()
        self.assertEqual(seen['stats_access_token'], 'Bearer private-current-token')
        self.run_turn(token='Bearer replacement-token')
        self.assertEqual(self.seen[-1]['stats_access_token'], 'Bearer replacement-token')
        persisted = repr(self.saver.storage) + repr(self.saver.writes)
        self.assertNotIn('private-current-token', persisted)
        self.assertNotIn('replacement-token', persisted)
        self.assertEqual(self.app.get_state(self.config()).values['stats_access_token'], '')


class MongoCheckpointTests(unittest.TestCase):
    def test_saver_uses_existing_mongo_and_dedicated_collections(self):
        mongo = MagicMock(db_name='existing-db')
        query_checkpoint_util.get_query_checkpointer.cache_clear()
        self.addCleanup(query_checkpoint_util.get_query_checkpointer.cache_clear)
        with patch.object(mongo_history_util, 'get_history_mongo_tool', return_value=mongo), \
                patch('langgraph.checkpoint.mongodb.MongoDBSaver') as factory:
            self.assertIs(query_checkpoint_util.get_query_checkpointer(), factory.return_value)
            query_checkpoint_util.get_query_checkpointer()
        factory.assert_called_once()
        self.assertEqual(factory.call_args.args, (mongo.client,))
        self.assertEqual(factory.call_args.kwargs['db_name'], 'existing-db')
        self.assertEqual(factory.call_args.kwargs['checkpoint_collection_name'], 'query_checkpoints')
        self.assertEqual(factory.call_args.kwargs['writes_collection_name'], 'query_checkpoint_writes')

    def test_clear_history_deletes_only_owners_checkpoints_and_pending_writes(self):
        mongo = MagicMock()
        collections = {name: MagicMock() for name in ('query_checkpoints', 'query_checkpoint_writes')}
        mongo.db.__getitem__.side_effect = collections.__getitem__
        mongo.chat_message.delete_many.return_value.deleted_count = 2
        with patch.object(mongo_history_util, 'get_history_mongo_tool', return_value=mongo):
            self.assertEqual(QueryService().clear_history('session', user_id='alice'), 2)
        expected = {'thread_id': query_checkpoint_util.query_thread_id('session', 'alice')}
        for collection in ('query_checkpoints', 'query_checkpoint_writes'):
            mongo.db[collection].delete_many.assert_called_once_with(expected)
        mongo.chat_message.delete_many.assert_called_once_with({'session_id': 'session', 'user_id': 'alice'})


if __name__ == '__main__':
    unittest.main()
