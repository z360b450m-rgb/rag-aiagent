"""历史压缩：使用实际 LangMem 算法和模型替身，不连接模型服务。"""

import copy
import json
import unittest
from unittest.mock import MagicMock, patch

from bson import ObjectId
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from knowledge.processor.query_process.config import QueryConfig
from knowledge.processor.query_process.state import create_default_state
from knowledge.processor.query_process.node.history_compress_node import HistoryCompressNode
from knowledge.processor.query_process.node import history_compress_node, request_parse_node, stats_node
from knowledge.processor.query_process.node.chat_node import ChatNode
from knowledge.processor.query_process.node.item_name_confirm_node import ItemNameConfirmNode
from knowledge.processor.query_process.node.answer_output_node import AnswerOutputNode
from knowledge.processor.query_process.node.review_plan_node import ReviewPlanNode
from knowledge.processor.query_process.node.history_load_node import HistoryLoadNode
from knowledge.processor.query_process.node import history_load_node
from knowledge.processor.query_process import main_graph
from knowledge.utils import mongo_history_util
from knowledge.test import test_query_checkpoint as checkpoint_tests


class HistoryCompressionTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(patch.stopall)
        self.config = QueryConfig(history_max_tokens=1800, history_summary_trigger=700,
                                  history_summary_tokens=150)
        self.node = HistoryCompressNode(self.config)
        self.inputs = []

        def summarize(prompt):
            self.inputs.append(prompt.to_messages() if hasattr(prompt, 'to_messages') else prompt)
            return AIMessage(content='用户希望循序学习，已确认先讲方法再练习。')

        self.model = MagicMock()
        self.model.bind.return_value = RunnableLambda(summarize)
        self.factory = patch.object(history_compress_node, 'get_llm_client', return_value=self.model).start()

    def rows(self, count, length=300):
        return [{'_id': f'{index + 1:024x}', 'role': 'user' if index % 2 == 0 else 'assistant',
                 'text': f'第{index}条消息：' + '内容' * (length // 2),
                 'task_context': {'review_focus_ids': ['selected']}}
                for index in range(count)]

    def test_short_history_is_unchanged_without_model_call(self):
        rows = self.rows(2, 50)
        state = self.node.process(create_default_state(history=copy.deepcopy(rows)))
        self.assertEqual([row['text'] for row in state['memory_messages']], [row['text'] for row in rows])
        self.assertEqual(state['history'], rows)
        self.assertEqual(state['running_summary'], {})
        self.factory.assert_not_called()

    def test_backlog_batches_cover_oldest_messages_and_keep_recent_original(self):
        rows = self.rows(20)
        state = self.node.process(create_default_state(history=copy.deepcopy(rows)))
        self.assertGreater(len(self.inputs), 1)
        covered = {message.id for batch in self.inputs for message in batch if message.id}
        covered.update(row['_memory_id'] for row in state['memory_messages'] if row.get('_memory_id'))
        self.assertEqual(covered, {row['_id'] for row in rows})
        self.assertIn(rows[0]['text'], self.inputs[0][1].content)
        self.assertEqual(state['memory_messages'][0]['role'], 'system')
        self.assertEqual(state['memory_messages'][-1]['text'], rows[-1]['text'])
        self.assertEqual(state['history'], rows)
        self.model.bind.assert_called_with(max_tokens=150)

    def test_existing_summary_is_updated_without_resummarizing_consumed_ids(self):
        first = self.node.process(create_default_state(history=self.rows(10)))
        saved = copy.deepcopy(first['running_summary'])
        self.inputs.clear()
        second = self.node.process(create_default_state(history=self.rows(15), running_summary=saved))
        newly_sent = {message.id for batch in self.inputs for message in batch if message.id}
        self.assertTrue(newly_sent)
        self.assertFalse(newly_sent.intersection(saved['summarized_message_ids']))
        self.assertIn(saved['summary'], '\n'.join(message.content for message in self.inputs[0]))
        self.assertTrue(set(saved['summarized_message_ids']).issubset(second['running_summary']['summarized_message_ids']))

    def test_large_single_message_keeps_all_parts_and_does_not_skip_unfinished_source(self):
        rows = self.rows(1, 4000)
        first = self.node.process(create_default_state(history=rows))
        self.assertFalse(first['running_summary']['last_source_message_id'])
        prepared, _, _ = self.node._prepare_rows(rows)
        covered = {message.id for batch in self.inputs for message in batch if message.id}
        covered.update(row['_memory_id'] for row in first['memory_messages'] if row.get('_memory_id'))
        self.assertEqual(covered, {row['_memory_id'] for row in prepared})
        saved = copy.deepcopy(first['running_summary'])
        self.inputs.clear()
        # 补入下一条消息后，上一条的剩余片段也进入摘要，才能推进数据库游标。
        next_rows = rows + [{'_id': f'{index:024x}', 'role': 'assistant', 'text': '后续说明' * 100}
                            for index in (2, 3, 4)]
        second = self.node.process(create_default_state(history=next_rows, running_summary=saved))
        self.assertEqual(second['running_summary']['last_source_message_id'], next_rows[1]['_id'])
        newly_sent = {message.id for batch in self.inputs for message in batch if message.id}
        self.assertFalse(newly_sent.intersection(saved['summarized_message_ids']))

    def test_failed_summary_keeps_previous_progress_and_bounded_recent_context(self):
        first = self.node.process(create_default_state(history=self.rows(5)))
        saved = copy.deepcopy(first['running_summary'])
        self.model.bind.return_value = RunnableLambda(lambda _: (_ for _ in ()).throw(RuntimeError('unavailable')))
        state = self.node.process(create_default_state(history=self.rows(20), running_summary=copy.deepcopy(saved)))
        self.assertEqual(state['running_summary'], saved)
        self.assertEqual(state['memory_messages'][0]['text'], saved['summary'])
        self.assertEqual(state['memory_messages'][-1]['text'], self.rows(20)[-1]['text'])
        self.assertLessEqual(sum(len(row['text']) for row in state['memory_messages']), 1800)

    def test_empty_history_reuses_summary_without_model_call(self):
        saved = {'summary': '仍需保留的条件', 'summarized_message_ids': ['old'],
                 'last_summarized_message_id': 'old', 'last_source_message_id': 'old'}
        state = self.node.process(create_default_state(running_summary=saved))
        self.assertEqual(state['memory_messages'], [{'role': 'system', 'text': saved['summary']}])
        self.factory.assert_not_called()

    def test_all_prompt_consumers_receive_summary_and_recent_text_without_metadata(self):
        text = '近期消息' * 200  # 长于旧的600字截断
        state = create_default_state(original_query='继续', history_compressed=True,
            memory_messages=[{'role': 'system', 'text': '需要保留的摘要'},
                             {'role': 'user', 'text': text, 'private_metadata': '不能发送'}],
            reranked_docs=[{'content': '检索资料' * 5000}])
        chat_prompt = ChatNode().process(copy.deepcopy(state))['prompt']
        answer_prompt = AnswerOutputNode()._build_prompt(copy.deepcopy(state))
        for prompt in (chat_prompt, answer_prompt):
            self.assertIn('需要保留的摘要', prompt)
            self.assertIn(text, prompt)
            self.assertNotIn('不能发送', prompt)
        item_node = ItemNameConfirmNode()
        with patch.object(item_node._item_name_extractor, 'extract_item_name',
                          return_value={'item_names': [], 'rewritten_query': '继续'}) as extract:
            item_node.process(copy.deepcopy(state))
        self.assertIn('需要保留的摘要', extract.call_args.args[1])
        self.assertIn(text, extract.call_args.args[1])
        self.assertNotIn('不能发送', extract.call_args.args[1])
        plan = {'action': 'chat', 'target': 'general', 'query': '继续'}
        model = MagicMock()
        model.invoke.return_value.content = json.dumps(plan)
        with patch.object(request_parse_node, 'get_llm_client', return_value=model):
            request_parse_node.RequestParseNode().process(copy.deepcopy(state))
        request_context = json.loads(model.invoke.call_args.args[0][1].content.split('：', 1)[1])
        self.assertEqual(request_context['history'], HistoryCompressNode.prompt_history(state))
        self.assertNotIn('private_metadata', str(request_context['history']))
        state['stats_access_token'] = 'Bearer token'
        model.invoke.return_value.content = json.dumps({'clarification': '请确认时间'})
        with patch.object(stats_node, 'get_llm_client', return_value=model):
            stats_node.StatsNode().process(copy.deepcopy(state))
        self.assertIn(text, model.invoke.call_args.args[0])
        self.assertIn('需要保留的摘要', model.invoke.call_args.args[0])

    def test_explicit_question_keeps_scope_filter_and_excludes_global_summary(self):
        rows = [{'role': 'system', 'text': '其他题目的全局摘要'},
                {'role': 'user', 'text': '旧题回答'},
                {'role': 'assistant', 'text': '旧题讲解', 'task_context': {'review_focus_ids': ['other']}},
                {'role': 'user', '_id': 'selected-answer', 'text': '当前回答' * 500},
                {'role': 'user', '_id': 'selected-answer', 'text': '当前回答后半段'},
                {'role': 'assistant', 'text': '当前讲解', 'task_context': {'review_focus_ids': ['selected']}}]
        encoded = ReviewPlanNode._lesson_history(rows, {'entry_id': 'selected'}, prepared=True)
        self.assertIn('当前回答' * 500, encoded)
        self.assertIn('当前回答后半段', encoded)
        self.assertIn('当前讲解', encoded)
        self.assertNotIn('旧题', encoded)
        self.assertNotIn('全局摘要', encoded)
        self.assertNotIn('task_context', encoded)

    def test_loader_requests_all_unsummarized_messages_at_saved_boundary(self):
        saved = {'last_source_message_id': '000000000000000000000010'}
        with patch.object(history_load_node, 'get_recent_messages', return_value=self.rows(20)) as read:
            state = HistoryLoadNode().process(create_default_state(session_id='s', user_id='alice', running_summary=saved))
        self.assertEqual(len(state['history']), 20)
        read.assert_called_once_with('s', limit=None, user_id='alice', after_message_id=saved['last_source_message_id'])

    def test_storage_cursor_is_owner_scoped_and_ties_use_message_id(self):
        mongo = MagicMock()
        oid = ObjectId()
        mongo.chat_message.find_one.return_value = {'_id': oid, 'ts': 10}
        mongo.chat_message.find.return_value.sort.return_value = []
        with patch.object(mongo_history_util, 'get_history_mongo_tool', return_value=mongo):
            mongo_history_util.get_recent_messages('s', limit=None, user_id='alice', after_message_id=str(oid))
        mongo.chat_message.find_one.assert_called_once_with({'session_id': 's', 'user_id': 'alice', '_id': oid})
        mongo.chat_message.find.assert_called_once_with({'session_id': 's', 'user_id': 'alice',
            '$or': [{'ts': {'$gt': 10}}, {'ts': 10, '_id': {'$gt': oid}}]})
        mongo.chat_message.find.return_value.sort.assert_called_once_with([('ts', 1), ('_id', 1)])

    def test_checkpoint_restores_summary_across_graph_recreation(self):
        # 复用查询服务集成夹具，实际执行新节点和官方检查点序列化。
        case = checkpoint_tests.QueryCheckpointTests()
        case.setUp()
        self.addCleanup(case.doCleanups)
        case.app = main_graph.create_query_graph(checkpointer=case.saver)
        case.app_getter.return_value = case.app
        case.history.return_value = self.rows(30, 350)
        case.run_turn()
        saved = copy.deepcopy(case.app.get_state(case.config()).values['running_summary'])
        self.assertTrue(saved['summary'])
        case.app_getter.return_value = main_graph.create_query_graph(checkpointer=case.saver)
        case.history.return_value = self.rows(32, 350)
        case.run_turn()
        state = case.app_getter.return_value.get_state(case.config()).values
        self.assertTrue(set(saved['summarized_message_ids']).issubset(state['running_summary']['summarized_message_ids']))
        self.assertEqual(case.seen[-1]['running_summary']['summary'], saved['summary'])
        self.assertNotIn('private-current-token', repr(case.saver.storage) + repr(case.saver.writes))


if __name__ == '__main__':
    unittest.main()
