"""待确认任务、可执行回答和短回复回归。"""
import copy
import json
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from knowledge.processor.query_process.state import create_default_state
from knowledge.processor.query_process.node.clarification_node import ClarificationNode
from knowledge.processor.query_process.node.request_parse_node import RequestParseNode, RequestPlan
from knowledge.processor.query_process.node.scope_resolve_node import ScopeResolveNode
from knowledge.processor.query_process.node.history_load_node import HistoryLoadNode
from knowledge.processor.query_process.node.chat_node import ChatNode
from knowledge.processor.query_process.node import request_parse_node, scope_resolve_node, history_load_node, answer_output_node
from knowledge.processor.query_process.main_graph import query_app
from knowledge.utils.clarification_util import public_choices
from knowledge.utils import mongo_history_util
from knowledge.test.test_request_routing import KB, OTHER_KB, plan, catalog


class ClarificationTests(unittest.TestCase):
    def setUp(self):
        self.catalog = patch('knowledge.services.document_library_service.list_libraries', return_value=[])
        self.catalog.start()
        self.addCleanup(self.catalog.stop)

    def pending(self, confirm=False):
        options = [{'label': '介绍设计展示', 'action': 'overview', 'target': 'wrong_entry',
                    'notebook_name': '设计展示', 'query': '介绍设计展示错题本的主要内容'}]
        if not confirm:
            options.append({'label': '查询题目数量', 'action': 'statistics', 'target': 'wrong_entry',
                            'notebook_name': '设计展示', 'query': '设计展示错题本有多少题'})
        question = '你是要介绍设计展示吗？' if confirm else '你要介绍内容，还是查询数量？'
        state = create_default_state(original_query='介绍这个仓库', kb_ids=[KB], answer=question,
            request_plan=plan(needs_clarification=True, clarification=question,
                clarification_kind='confirm' if confirm else 'choose', clarification_options=options))
        return ClarificationNode().process(state)['pending_request']

    def resume(self, text, pending=None, **overrides):
        state = create_default_state(original_query=text, pending_request=pending or self.pending(),
            user_id='alice', stats_access_token='Bearer verified', kb_ids=[KB], **overrides)
        with patch.object(request_parse_node, 'get_llm_client') as model:
            RequestParseNode().process(state)
            model.assert_not_called()
        return state

    def test_confirmation_executes_saved_task_without_model_guessing(self):
        for text in ('是的', '是的。', '好的', '确认'):
            state = self.resume(text, self.pending(True))
            self.assertEqual(state['request_plan']['action'], 'overview')
            self.assertEqual(state['rewritten_query'], '介绍设计展示错题本的主要内容')
            self.assertEqual(state['pending_request'], {})
            with patch.object(scope_resolve_node, 'load_notebook_catalog', return_value=catalog()):
                ScopeResolveNode().process(state)
            self.assertEqual(state['notebook_ids'], ['book'])

    def test_ordinal_button_text_and_label_choose_same_operation(self):
        for text in ('第二个', '2', '选择二', '查询题目数量', '设计展示错题本有多少题'):
            state = self.resume(text)
            self.assertEqual(state['request_plan']['action'], 'statistics')
            self.assertFalse(state['answer'])

    def test_chat_prompt_uses_executable_question_after_short_reply(self):
        pending = self.pending()
        pending['options'][1]['plan'] = plan(action='chat', target='general', notebook_name='',
            query='MySQL应该用什么字段保存长文本？')
        state = self.resume('第二个', pending)
        ChatNode().process(state)
        self.assertIn('MySQL应该用什么字段保存长文本？', state['prompt'])

    def test_selected_notebook_catalog_is_given_to_parser_and_reused_for_scope(self):
        model = MagicMock()
        model.invoke.return_value = SimpleNamespace(content=json.dumps(plan(action='overview',
            notebook_name='', query='介绍当前选中的错题知识库')))
        state = create_default_state(original_query='介绍这个仓库', user_id='alice',
            kb_ids=[KB], stats_access_token='Bearer verified')
        with patch.object(request_parse_node, 'load_notebook_catalog', return_value=catalog()), \
                patch.object(request_parse_node, 'get_llm_client', return_value=model):
            RequestParseNode().process(state)
        background = json.loads(model.invoke.call_args.args[0][1].content.split('：', 1)[1])
        self.assertEqual(background['selected_resource_notebooks'], ['设计展示'])
        with patch.object(scope_resolve_node, 'load_notebook_catalog') as lookup:
            ScopeResolveNode().process(state)
        lookup.assert_not_called()
        self.assertIn('包含错题本：设计展示', state['rewritten_query'])

    def test_ambiguous_yes_does_not_arbitrarily_select_task(self):
        state = self.resume('是的')
        ScopeResolveNode().process(state)
        self.assertTrue(state['answer'])
        self.assertEqual(len(state['clarification_choices']), 3)
        self.assertTrue(state['pending_request'])

    def test_negative_reindexes_choices_and_keeps_followup_available(self):
        state = self.resume('不是', self.pending(True))
        self.assertIsNone(state['pending_request']['default_option_id'])
        self.assertEqual(state['clarification_choices'][0]['id'], '1')
        self.assertTrue(self.resume('第一个', state['pending_request'])['answer'].startswith('已取消'))

    def test_cancel_clears_pending_and_old_task(self):
        for text in ('取消', '取消这次请求', '第三个'):
            state = self.resume(text, active_context={'target': 'wrong_entry'})
            ScopeResolveNode().process(state)
            self.assertEqual(state['pending_request'], {})
            self.assertEqual(state['task_context'], {})

    def test_invalid_ordinal_retains_options(self):
        state = self.resume('第四个')
        self.assertIn('没有对应', state['answer'])
        self.assertTrue(state['pending_request'])

    def test_changed_selection_does_not_execute_saved_scope(self):
        state = create_default_state(original_query='是的', pending_request=self.pending(True), kb_ids=[OTHER_KB])
        with patch.object(request_parse_node, 'get_llm_client') as model:
            RequestParseNode().process(state)
        model.assert_not_called()
        self.assertIn('选择已经变化', state['answer'])
        self.assertFalse(state['pending_request'])

    def test_new_topic_is_parsed_and_clears_old_pending(self):
        model = MagicMock()
        model.invoke.return_value = SimpleNamespace(content=json.dumps(plan(action='chat', target='general',
            notebook_name='', query='帮我写首诗')))
        state = create_default_state(original_query='帮我写首诗', pending_request=self.pending())
        with patch.object(request_parse_node, 'get_llm_client', return_value=model):
            RequestParseNode().process(state)
        self.assertEqual(state['request_plan']['action'], 'chat')
        self.assertFalse(state['pending_request'])
        self.assertIn('介绍这个仓库', model.invoke.call_args.args[0][1].content)

    def test_latest_assistant_clears_pending_instead_of_loading_older_task(self):
        for latest in ({}, None):
            rows = [{'role': 'assistant', 'pending_request': self.pending()},
                    {'role': 'assistant', 'pending_request': latest}]
            with patch.object(history_load_node, 'get_recent_messages', return_value=rows):
                state = HistoryLoadNode().process(create_default_state(session_id='s', user_id='alice'))
            self.assertEqual(state['pending_request'], {})

    def test_option_models_cannot_invent_ids_or_invalid_operations(self):
        for extra in ({'kb_ids': [OTHER_KB]}, {'action': 'chat'}, {'target': 'document'}):
            option = copy.deepcopy(self.pending()['options'][0]['plan'])
            option = {key: option[key] for key in ('action', 'target', 'notebook_name', 'query')}
            option['label'] = '执行'
            option.update(extra)
            with self.assertRaises(ValueError):
                RequestPlan.model_validate(plan(needs_clarification=True, clarification='选择操作',
                                                clarification_options=[option]))

    def test_confirmation_must_reference_exactly_one_explicit_operation(self):
        with self.assertRaises(ValueError):
            RequestPlan.model_validate(plan(needs_clarification=True, clarification='确认吗？',
                                            clarification_kind='confirm', clarification_options=[]))

    def test_duplicate_names_use_owned_catalog_and_revalidate_selected_id(self):
        data = catalog()
        data['items'].append({'id': 'other-book', 'name': '设计展示'})
        data['indexes'].append({'kb_id': OTHER_KB, 'notebook_id': 'other-book', 'indexed_count': 2})
        state = create_default_state(original_query='介绍设计展示', request_plan=plan(action='overview'),
            rewritten_query='介绍设计展示', user_id='alice', stats_access_token='Bearer verified')
        with patch.object(scope_resolve_node, 'load_notebook_catalog', return_value=data):
            ScopeResolveNode().process(state)
        ClarificationNode().process(state)
        resumed = create_default_state(original_query='第二个', pending_request=state['pending_request'],
            user_id='alice', stats_access_token='Bearer verified')
        RequestParseNode().process(resumed)
        with patch.object(scope_resolve_node, 'load_notebook_catalog', return_value=data):
            ScopeResolveNode().process(resumed)
        self.assertEqual(resumed['notebook_ids'], ['other-book'])
        removed = copy.deepcopy(data)
        removed['items'] = [data['items'][0]]
        resumed = create_default_state(original_query='第二个', pending_request=state['pending_request'],
            user_id='alice', stats_access_token='Bearer verified')
        RequestParseNode().process(resumed)
        with patch.object(scope_resolve_node, 'load_notebook_catalog', return_value=removed):
            ScopeResolveNode().process(resumed)
        self.assertTrue(resumed['answer'])
        self.assertFalse(resumed['notebook_ids'])

    def test_graph_saves_pending_and_streams_public_choices_only(self):
        pending = self.pending()
        model = MagicMock()
        model.invoke.return_value = SimpleNamespace(content=json.dumps(plan(needs_clarification=True,
            clarification='选择操作', clarification_options=[{'label': '介绍内容', 'action': 'overview',
                'target': 'wrong_entry', 'notebook_name': '设计展示', 'query': '介绍设计展示'}])))
        with patch.object(request_parse_node, 'get_llm_client', return_value=model), \
                patch.object(history_load_node, 'get_recent_messages', return_value=[]), \
                patch.object(answer_output_node, 'save_chat_message') as save, \
                patch.object(answer_output_node, 'push_sse_event') as events:
            state = query_app.invoke(create_default_state(original_query='介绍这个仓库',
                session_id='probe', task_id='probe', is_stream=True))
        self.assertEqual(save.call_args.kwargs['pending_request'], state['pending_request'])
        final = events.call_args.args[2]
        self.assertEqual(final['clarification_choices'], public_choices(state['pending_request']))
        self.assertNotIn('plan', str(final['clarification_choices']))

    def test_mongo_document_persists_pending_with_owner(self):
        mongo = MagicMock()
        with patch.object(mongo_history_util, 'get_history_mongo_tool', return_value=mongo):
            mongo_history_util.save_chat_message('s', 'assistant', '确认吗？', user_id='alice',
                                                pending_request=self.pending(True))
        document = mongo.chat_message.insert_one.call_args.args[0]
        self.assertEqual(document['user_id'], 'alice')
        self.assertEqual(document['pending_request']['default_option_id'], '1')


if __name__ == '__main__':
    unittest.main()
