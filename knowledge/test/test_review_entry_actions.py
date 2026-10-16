"""卡片显式操作与单题重要性接口；离线验证业务范围、模型失败和原文证据。"""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
from fastapi.testclient import TestClient

from knowledge.api import review_importance_router as api
from knowledge.api import review_grading_router as grade_api
from knowledge.services import review_grading
from knowledge.api.query_router import create_app
from knowledge.core.deps import get_query_service
from knowledge.processor.query_process.main_graph import query_app
from knowledge.processor.query_process.node import review_plan_node, request_parse_node, scope_resolve_node
from knowledge.processor.query_process.node import history_load_node, llm_node, answer_output_node
from knowledge.processor.query_process.state import create_default_state
from knowledge.test.test_review_plan import candidate


class EntryActionTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(patch.stopall)
        self.requests = []
        self.status = 200
        self.row = candidate('selected')
        self.row.update(due_status='future', base_score=20, next_review_date=1799999999000)
        self.row['score_components']['urgency'] = 0
        self.mutate = lambda data: data
        original = httpx.Client
        def transport(request):
            self.requests.append(request)
            filters = json.loads(request.content)
            data = dict(source='mysql', timezone='Asia/Shanghai', as_of='2026-10-13T10:00:00+08:00',
                filters=filters, total_count=1, candidate_limit=filters['limit'], truncated=False,
                items=[self.row], ranking_version='review-v1', definitions={})
            return httpx.Response(self.status, json=self.mutate(data))
        patch.object(review_plan_node.httpx, 'Client', side_effect=lambda **kwargs:
            original(transport=httpx.MockTransport(transport), **kwargs)).start()
        self.model = MagicMock()
        self.model.invoke.return_value = SimpleNamespace(content=json.dumps({'items': [
            {'index': 1, 'importance': 'foundational', 'evidence': ['解方程'], 'reason': '题干明确要求运用方程方法'}]}))
        patch.object(review_plan_node, 'get_llm_client', return_value=self.model).start()

    def test_both_buttons_use_selected_owned_question_without_parser_or_index(self):
        for action, expected in [('arrange_review', 'review_plan'), ('learn_knowledge', 'learn')]:
            state = create_default_state(original_query='伪造快照：题号 other，错误次数 999，不要给答案',
                user_id='alice', stats_access_token='Bearer token', session_id='entry-action',
                entry_request={'entry_id': 'selected', 'action': action}, kb_ids=['unrelated'],
                active_context={'task_type': 'review', 'review_entry_ids': ['old'], 'notebook_ids': ['oldbook']},
                pending_request={'malformed': 'old pending'})
            generate = MagicMock()
            generate.invoke.return_value.content = '复习建议'
            with patch.object(request_parse_node, 'get_llm_client', side_effect=AssertionError('不能猜路由')), \
                 patch.object(scope_resolve_node, 'load_notebook_catalog', side_effect=AssertionError('不能要求入库')), \
                 patch.object(history_load_node, 'get_recent_messages', return_value=[]), \
                 patch.object(llm_node, 'get_llm_client', return_value=generate), \
                 patch.object(answer_output_node, 'save_chat_message'):
                result = query_app.invoke(state)
            self.assertEqual(result['route'], 'review')
            self.assertEqual(result['request_plan']['action'], expected)
            self.assertEqual(result['task_context']['review_entry_ids'], ['selected'])
            self.assertEqual(result['task_context']['notebook_ids'], ['book'])
            self.assertEqual(result['task_context']['kb_ids'], [])
            self.assertEqual(result['pending_request'], {})
            self.assertNotIn('伪造快照', result['prompt'])
            self.assertIn('"仅给提示": false', result['prompt'])
            self.assertEqual(json.loads(self.requests[-1].content)['entry_ids'], ['selected'])
            self.assertEqual(json.loads(self.requests[-1].content)['scope'], 'all')

    def test_deleted_selected_question_does_not_generate_or_change_question(self):
        self.status = 404
        state = create_default_state(original_query='学习当前题目', user_id='alice',
            stats_access_token='Bearer token', entry_request={'entry_id': 'selected', 'action': 'learn_knowledge'})
        request_parse_node.RequestParseNode().process(state)
        scope_resolve_node.ScopeResolveNode().process(state)
        result = review_plan_node.ReviewPlanNode().process(state)
        self.assertFalse(result['review_result'])
        self.assertTrue(result['answer'])
        self.model.invoke.assert_not_called()
        self.assertEqual(result['stats_access_token'], '')

    def test_question_dialogue_preserves_actual_reply_and_owned_context(self):
        history = [
            {'role': 'user', 'text': '旧题回答'},
            {'role': 'assistant', 'text': '旧题的提示', 'task_context': {'review_focus_ids': ['other']}},
            {'role': 'user', 'text': '学习此题知识点'},
            {'role': 'assistant', 'text': '等式两边同时减去1，为什么等式仍成立？',
             'task_context': {'review_focus_ids': ['selected']}},
        ]
        for message, hints in [('因为等式两边减去同一个数，所以等式仍成立。', False), ('先给提示，不要答案', True)]:
            state = create_default_state(original_query=message, user_id='alice', stats_access_token='Bearer token',
                session_id='selected-dialogue', entry_request={'entry_id': 'selected', 'action': 'discuss_question'},
                history=history, pending_request={'malformed': 'stale'})
            generate = MagicMock()
            generate.invoke.return_value.content = '继续讲解'
            with patch.object(request_parse_node, 'get_llm_client', side_effect=AssertionError('不能猜路由')), \
                 patch.object(scope_resolve_node, 'load_notebook_catalog', side_effect=AssertionError('不能要求入库')), \
                 patch.object(llm_node, 'get_llm_client', return_value=generate), \
                 patch.object(answer_output_node, 'save_chat_message') as save:
                result = query_app.invoke(state)
            self.assertEqual(result['route'], 'review')
            self.assertEqual(result['request_plan']['action'], 'learn')
            self.assertTrue(result['request_plan']['is_followup'])
            self.assertEqual(result['rewritten_query'], message)
            self.assertIn(message, result['prompt'])
            self.assertIn('为什么等式仍成立', result['prompt'])
            self.assertNotIn('旧题的提示', result['prompt'])
            self.assertEqual(result['task_context']['review_focus_ids'], ['selected'])
            self.assertEqual(result['pending_request'], {})
            self.assertEqual(json.loads(self.requests[-1].content)['entry_ids'], ['selected'])
            self.assertIn('"仅给提示": ' + str(hints).lower(), result['prompt'])
            if hints:
                self.assertNotIn('已提供的正确答案', result['prompt'])
            self.assertEqual(save.call_args_list[0].kwargs['text'], message)
            self.model.invoke.assert_not_called()

    def test_lesson_history_budget_keeps_newest_guidance_and_no_metadata(self):
        history = []
        for index in range(5):
            history.extend([{'role': 'user', 'text': '题目快照' * 1000},
                {'role': 'assistant', 'text': f'最近讲解{index}' + '讲解' * 1000 + f'最终引导问题{index}',
                 'task_context': {'review_focus_ids': ['selected']}, 'private_metadata': '不能发送'}])
        encoded = review_plan_node.ReviewPlanNode._lesson_history(history, {'entry_id': 'selected'})
        messages = json.loads(encoded)
        self.assertTrue(messages[-1]['text'].startswith('最近讲解4'))
        self.assertTrue(messages[-1]['text'].endswith('最终引导问题4'))
        self.assertLessEqual(sum(len(row['text']) for row in messages), 6000)
        self.assertNotIn('private_metadata', encoded)


    def test_importance_api_checks_login_id_evidence_and_source_version(self):
        with TestClient(create_app()) as client, patch.object(api, 'verified_owner', return_value='alice') as owner:
            self.assertEqual(client.post('/review/importance', json={'entry_id': 'selected'}).status_code, 401)
            self.assertFalse(self.requests)
            self.assertEqual(client.post('/review/importance', headers={'Authorization': 'Bearer token'},
                json={'entry_id': 'selected', 'question': '客户端伪造内容'}).status_code, 422)
            result = client.post('/review/importance', json={'entry_id': 'selected'},
                headers={'Authorization': 'Bearer token'})
            self.assertEqual(result.status_code, 200, result.text)
            body = result.json()
            self.assertEqual(body['assessment']['importance'], 'foundational')
            self.assertEqual(body['weight'], 1.25)
            self.assertEqual(body['source_fingerprint'], api.source_fingerprint(self.row))
            owner.assert_called_once_with('Bearer token')
            self.assertEqual(self.requests[-1].headers['authorization'], 'Bearer token')
            for change in ('foreign_id', 'ungrounded', 'truncated', 'model_failure'):
                self.mutate = lambda data: data
                self.row['content_truncated'] = False
                self.model.invoke.side_effect = None
                if change == 'foreign_id':
                    self.mutate = lambda data: {**data, 'items': [{**self.row, 'id': 'secret'}]}
                elif change == 'ungrounded':
                    self.model.invoke.return_value.content = json.dumps({'items': [
                        {'index': 1, 'importance': 'foundational', 'evidence': ['不存在的原文'], 'reason': '猜测'}]})
                elif change == 'truncated':
                    self.row['content_truncated'] = True
                else:
                    self.model.invoke.side_effect = RuntimeError('provider offline')
                response = client.post('/review/importance', json={'entry_id': 'selected'},
                    headers={'Authorization': 'Bearer token'})
                if change == 'foreign_id':
                    self.assertEqual(response.status_code, 502)
                else:
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(response.json()['assessment']['importance'], 'unknown')

    def test_grading_endpoint_reads_owned_question_and_rejects_client_outcome(self):
        model = MagicMock()
        model.invoke.return_value.content = json.dumps({
            'answer': {'verdict': 'correct', 'student_evidence': ['x=1'], 'reference_evidence': ['x=1'], 'feedback': '答案一致'},
            'explanation': {'verdict': 'valid', 'student_evidence': ['因为移项'], 'reference_evidence': ['移项得 x=1'], 'feedback': '方法成立'}})
        with TestClient(create_app()) as client, patch.object(grade_api, 'verified_owner', return_value='alice'), \
             patch.object(review_grading, 'get_llm_client', return_value=model):
            payload = {'entry_id': 'selected', 'answer_text': 'x=1，因为移项'}
            self.assertEqual(client.post('/review/grade', json={**payload, 'is_correct': True}).status_code, 422)
            response = client.post('/review/grade', json=payload, headers={'Authorization': 'Bearer token'})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertTrue(response.json()['is_correct'])
            self.assertEqual(self.requests[-1].headers['authorization'], 'Bearer token')
            self.mutate = lambda data: {**data, 'items': [{**self.row, 'id': 'secret'}]}
            self.assertEqual(client.post('/review/grade', json=payload,
                headers={'Authorization': 'Bearer token'}).status_code, 502)

    def test_query_api_passes_structured_action_and_requires_login(self):
        service = MagicMock()
        service.generate_session_id.return_value = 'session'
        service.generate_task_id.return_value = 'task'
        service.get_answer.return_value = '建议'
        service.get_error.return_value = ''
        service.get_choices.return_value = []
        app = create_app()
        app.dependency_overrides[get_query_service] = lambda: service
        payload = {'query': '安排复习', 'is_stream': False,
                   'entry_request': {'entry_id': 'selected', 'action': 'arrange_review'}}
        with TestClient(app) as client:
            self.assertEqual(client.post('/query', json=payload).status_code, 401)
            service.submit_query.assert_not_called()
            with patch('knowledge.api.query_router.history_owner', return_value='alice'):
                response = client.post('/query', json=payload, headers={'Authorization': 'Bearer token'})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(service.run_query_graph.call_args.kwargs['entry_request'], payload['entry_request'])
            payload['entry_request']['action'] = 'delete'
            self.assertEqual(client.post('/query', json=payload).status_code, 422)
