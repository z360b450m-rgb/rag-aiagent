"""复习分支、证据重排序、教学追问和HTTP边界验证，使用离线替身。"""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx

from knowledge.processor.query_process.node import review_plan_node as module
from knowledge.processor.query_process.node.review_plan_node import ReviewPlanNode
from knowledge.processor.query_process.node.request_parse_node import RequestPlan, RequestParseNode
from knowledge.processor.query_process.node import request_parse_node, scope_resolve_node, history_load_node, llm_node, answer_output_node
from knowledge.processor.query_process.node.scope_resolve_node import ScopeResolveNode
from knowledge.processor.query_process.node.dispatch_node import DispatchNode
from knowledge.processor.query_process.main_graph import query_app
from knowledge.processor.query_process.state import create_default_state
from knowledge.test.test_request_routing import catalog, KB


def candidate(ident='a', base=40):
    return dict(id=ident, notebook_id='book', title='方程题', subject='数学', tags=['方程'],
        question='解方程 x+1=2', wrong_answer='x=3', correct_answer='移项得 x=1', material='',
        content_truncated=False, has_visual_content=False, due_status='today', next_review_date=1,
        mastery_level=0 if base == 40 else 1, review_count=1, wrong_count=0, learning_tags=['复习1次','答错0次'],
        incorrect_count=0, judged_count=0, recent_incorrect_count=0, recent_judged_count=0,
        match_basis='scope', base_score=base,
        score_components={'urgency':20, 'repeated_errors':0, 'recent_error_rate':0, 'mastery':base-20})


class ReviewPlanTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(patch.stopall)
        self.requests = []
        self.items = [candidate('a', 40), candidate('b', 35)]
        self.status = 200
        self.mutate = lambda data: data
        original = httpx.Client
        def transport(request):
            self.requests.append(request)
            filters = json.loads(request.content)
            rows = self.items
            if filters['entry_ids']:
                rows = [row for row in rows if row['id'] in filters['entry_ids']]
            data = dict(source='mysql', timezone='Asia/Shanghai', as_of='2026-10-13T10:00:00+08:00',
                filters=filters, total_count=len(rows), candidate_limit=30, truncated=False,
                items=rows, ranking_version='review-v1', definitions={})
            return httpx.Response(self.status, json=self.mutate(data))
        patch.object(module.httpx, 'Client', side_effect=lambda **kwargs:
            original(transport=httpx.MockTransport(transport), **kwargs)).start()
        self.model = MagicMock()
        self.model.invoke.return_value = SimpleNamespace(content=json.dumps({'items': [
            {'index':1, 'importance':'ordinary', 'evidence':['解方程'], 'reason':'单项练习'},
            {'index':2, 'importance':'integrative', 'evidence':['移项得 x=1'], 'reason':'教学评估建议'}]}))
        patch.object(module, 'get_llm_client', return_value=self.model).start()

    def state(self, **overrides):
        args = dict(original_query='给我今日复习内容', rewritten_query='给我今日复习内容',
            user_id='alice', stats_access_token='Bearer private-token',
            request_plan=RequestPlan(action='review_plan', target='wrong_entry', query='给我今日复习内容').model_dump(),
            task_context={'target':'wrong_entry', 'notebook_ids':[], 'kb_ids':[], 'current_question':None})
        args.update(overrides)
        return create_default_state(**args)

    def run_node(self, **overrides):
        return ReviewPlanNode().process(self.state(**overrides))

    def test_grounded_rerank_links_and_no_credential_in_prompt_or_context(self):
        state = self.run_node()
        self.assertEqual([row['id'] for row in state['review_result']['items']], ['b', 'a'])
        self.assertEqual(state['review_result']['items'][0]['priority_score'], 0.75)
        self.assertIn('#/notebooks/book/entries/b', state['prompt'])
        self.assertEqual(state['task_context']['review_entry_ids'], ['b', 'a'])
        self.assertNotIn('private-token', state['prompt'] + str(state['task_context']))
        self.assertEqual(state['stats_access_token'], '')
        self.assertEqual(self.requests[0].url.path, '/api/review-agent/review-candidates')
        self.assertEqual(self.requests[0].headers['authorization'], 'Bearer private-token')

    def test_ungrounded_duplicate_and_unavailable_importance_fall_back(self):
        for items in ([{'index':1,'importance':'integrative','evidence':['不存在的证据'],'reason':'猜测'},
                       {'index':2,'importance':'ordinary','evidence':['解方程'],'reason':'普通'}],
                      [{'index':1,'importance':'ordinary','evidence':[],'reason':'普通'}]*2):
            self.model.invoke.return_value.content = json.dumps({'items':items})
            result = self.run_node()['review_result']
            self.assertEqual(result['items'][0]['id'], 'a')
            self.assertEqual(result['items'][0]['importance_weight'], 1.0)
        self.model.invoke.side_effect = RuntimeError('offline')
        state = self.run_node()
        self.assertFalse(state['answer'])
        self.assertEqual(state['review_result']['importance_status'], 'unavailable')

    def test_future_count_invalid_scope_duplicates_and_filter_tampering_rejected(self):
        def future(data):
            data['items'][0]['due_status'] = 'future'
            return data
        mutations = [future,
            lambda data:{**data,'total_count':0},
            lambda data:{**data,'filters':{}},
            lambda data:{**data,'items':[candidate('a'), candidate('a')]}]
        for mutate in mutations:
            self.mutate = mutate
            state = self.run_node()
            self.assertTrue(state['answer'])
            self.assertFalse(state['review_result'])
            self.items = [candidate('a'),candidate('b',35)]

    def test_auth_http_failure_and_empty_do_not_generate_fake_plan(self):
        state = self.run_node(stats_access_token='')
        self.assertIn('需要登录', state['answer'])
        self.assertEqual(self.requests, [])
        for status in (401,500):
            self.status = status
            self.assertTrue(self.run_node()['answer'])
        self.status = 200
        self.items = []
        self.assertIn('没有匹配', self.run_node()['answer'])
        self.model.invoke.assert_not_called()

    def test_lesson_ordinal_revalidates_id_and_preserves_original_list(self):
        previous = self.run_node()['task_context']
        self.model.reset_mock()
        plan = RequestPlan(action='learn', target='wrong_entry', query='讲解第二道',
                           is_followup=True, review={'question_number':2}).model_dump()
        state = self.run_node(request_plan=plan, active_context=previous)
        self.assertEqual(json.loads(self.requests[-1].content)['entry_ids'], ['a'])
        self.assertEqual(json.loads(self.requests[-1].content)['scope'], 'all')
        self.assertEqual(state['review_result']['items'][0]['display_number'], 2)
        self.assertEqual(state['task_context']['review_entry_ids'], ['b','a'])
        self.assertEqual(state['task_context']['review_focus_ids'], ['a'])
        self.assertIn('简短检查问题', state['prompt'])
        self.model.invoke.assert_not_called()

    def test_generation_context_formats_dates_and_hides_answer_for_hints(self):
        from datetime import datetime, timezone, timedelta
        self.items[0]['next_review_date'] = int(datetime(2026,10,13,23,tzinfo=timezone(timedelta(hours=8))).timestamp()*1000)
        first = self.run_node()
        self.assertIn('2026-10-13T23:00:00+08:00',first['prompt'])
        self.assertNotIn('next_review_date',first['prompt'])
        plan = RequestPlan(action='learn',target='wrong_entry',query='先给提示',is_followup=True,
                           review={'question_number':2}).model_dump()
        result = self.run_node(original_query='讲解第二道，先给提示', rewritten_query='讲解第二道，先给提示',
            request_plan=plan,active_context=first['task_context'])
        self.assertNotIn('移项得 x=1',result['prompt'])
        self.assertIn('"仅给提示": true',result['prompt'])

    def test_ordinal_with_changed_scope_or_out_of_range_cannot_select(self):
        previous = {'task_type':'review','review_entry_ids':['a'],'notebook_ids':['book'],'kb_ids':[KB]}
        plan = RequestPlan(action='learn', target='wrong_entry', query='讲解第一道',
            is_followup=True, review={'question_number':1}).model_dump()
        self.assertTrue(self.run_node(request_plan=plan,active_context=previous)['answer'])
        self.assertEqual(self.requests, [])

    def test_point_filter_and_followup_budget_are_preserved(self):
        self.items[0]['match_basis'] = self.items[1]['match_basis'] = 'exact_tag'
        plan = RequestPlan(action='review_plan',target='wrong_entry',query='复习方程',
            review={'knowledge_point':'方程','scope':'all','limit':1,'minutes':15}).model_dump()
        first = self.run_node(request_plan=plan)
        follow = RequestPlan(action='review_plan',target='wrong_entry',query='改为两道',is_followup=True,
            review={'limit':2}).model_dump()
        state = self.run_node(request_plan=follow,active_context=first['task_context'])
        request = json.loads(self.requests[-1].content)
        self.assertEqual(request['knowledge_point'], '方程')
        self.assertEqual(request['scope'], 'all')
        self.assertEqual(state['review_result']['review_options']['minutes'],15)
        self.assertEqual(state['review_result']['selected_count'],2)

    def test_risk_replaces_legacy_score_and_importance_is_separate(self):
        for row,probability in zip(self.items,[0.9,0.1]):
            row['risk'] = dict(probability=probability,source='das3h',model_version='test',
                fallback_reason=None,evidence_count=0,confidence='no_record',validated=True)
        state = self.run_node()
        self.assertEqual(state['review_result']['items'][0]['id'],'a')
        self.assertAlmostEqual(state['review_result']['items'][1]['priority_score'],0.15)
        self.assertEqual(state['review_result']['items'][0]['risk']['probability'],0.9)
        self.assertIn('"风险预测百分比": null',state['prompt'])

    def test_time_budget_can_choose_fewer_questions_and_unaffordable_returns_hint(self):
        plan = RequestPlan(action='review_plan',target='wrong_entry',query='五分钟复习',review={'minutes':5}).model_dump()
        state = self.run_node(request_plan=plan)
        self.assertEqual(state['review_result']['selected_count'],1)
        self.assertEqual(state['review_result']['selection']['estimated_seconds'],300)
        plan['review']['minutes'] = 1
        state = self.run_node(request_plan=plan)
        self.assertIn('预算不足',state['answer'])

    def test_invalid_or_falsely_validated_risk_is_rejected(self):
        self.items[0]['risk'] = dict(probability=0.9,source='beta_binomial',model_version=None,
            fallback_reason='model_missing',evidence_count=0,confidence='no_record',validated=False)
        self.assertTrue(self.run_node()['answer'])
        self.items[0]['risk'].update(source='das3h',model_version='fake')
        self.assertTrue(self.run_node()['answer'])

    def test_unindexed_named_and_selected_notebooks_enter_business_review(self):
        for name,selected in (('设计展示',[]),('',[KB])):
            state = self.state(kb_ids=selected,request_plan=RequestPlan(action='review_plan',target='wrong_entry',
                notebook_name=name,query='开始复习').model_dump())
            with patch.object(scope_resolve_node,'load_notebook_catalog',return_value=catalog(0)):
                ScopeResolveNode().process(state)
            DispatchNode().process(state)
            self.assertEqual(state['route'],'review')
            self.assertEqual(state['notebook_ids'],['book'])
            self.assertFalse(state['answer'])

    def test_parser_validates_new_action_conditions_and_prompt_protocol(self):
        plan = RequestPlan(action='review_plan', target='wrong_entry', query='复习方程',
                           review={'knowledge_point':'方程','scope':'all'}).model_dump()
        model = MagicMock()
        model.invoke.return_value.content = json.dumps(plan)
        with patch.object(request_parse_node,'get_llm_client',return_value=model):
            state = RequestParseNode().process(self.state())
        self.assertEqual(state['request_plan']['review']['knowledge_point'],'方程')
        self.assertIn('今日复习', model.invoke.call_args.args[0][0].content)
        for data in ({'target':'document'}, {'action':'chat','target':'general'},
                     {'review':{'entry_id':'invented'}}, {'review':{'question_number':1}}, {'review':{'limit':100}}):
            with self.assertRaises(ValueError):
                RequestPlan.model_validate({**plan,**data})

    def test_model_cannot_guess_singular_question_in_multiple_review_results(self):
        previous = {'task_type':'review','target':'wrong_entry','review_entry_ids':['a','b'],
                    'notebook_ids':[],'kb_ids':[],'current_question':None}
        plan = RequestPlan(action='learn',target='wrong_entry',query='这道题怎么做',
                           is_followup=True,review={'scope':'due','limit':5}).model_dump()
        model = MagicMock()
        model.invoke.return_value.content = json.dumps(plan)
        with patch.object(request_parse_node,'get_llm_client',return_value=model):
            state = RequestParseNode().process(self.state(original_query='这道题怎么做', active_context=previous))
        self.assertTrue(state['request_plan']['needs_clarification'])
        self.assertEqual(len(state['request_plan']['clarification_options']),2)
        ScopeResolveNode().process(state)
        DispatchNode().process(state)
        self.assertEqual(state['route'],'clarify')
        plan['review']['question_number'] = 1
        plan['review']['knowledge_point'] = '方程'
        model.invoke.return_value.content = json.dumps(plan)
        with patch.object(request_parse_node,'get_llm_client',return_value=model):
            state = RequestParseNode().process(self.state(original_query='这道题怎么做',active_context=previous))
        self.assertTrue(state['request_plan']['needs_clarification'])
        self.assertIsNone(state['request_plan']['review']['question_number'])

    def test_lesson_inherited_due_filter_does_not_replace_selected_question(self):
        previous = self.run_node()['task_context']
        self.items[1]['due_status'] = 'future'
        self.items[1]['score_components']['urgency'] = 0
        self.items[1]['base_score'] = 15
        plan = RequestPlan(action='learn',target='wrong_entry',query='讲解第一道',is_followup=True,
                           review={'question_number':1,'scope':'due','limit':5}).model_dump()
        state = self.run_node(request_plan=plan,active_context=previous)
        self.assertFalse(state['answer'])
        self.assertEqual(state['review_result']['items'][0]['id'],'b')
        self.assertEqual(json.loads(self.requests[-1].content)['scope'],'all')

    def test_graph_review_reuses_llm_and_unified_history_without_rag(self):
        def parse(state):
            state['request_plan'] = self.state()['request_plan']
            state['rewritten_query'] = state['original_query']
            return state
        generate = MagicMock()
        generate.invoke.return_value.content = '先复习方程题，再核对移项步骤。'
        with patch.object(RequestParseNode,'process',side_effect=parse), \
             patch.object(history_load_node,'get_recent_messages',return_value=[]), \
             patch.object(llm_node,'get_llm_client',return_value=generate), \
             patch.object(answer_output_node,'save_chat_message') as saved:
            result = query_app.invoke(self.state(session_id='review-test',task_id='review-test'))
        self.assertEqual(result['route'],'review')
        self.assertEqual(result['answer'],'先复习方程题，再核对移项步骤。')
        self.assertEqual(generate.invoke.call_count,1)
        self.assertEqual(saved.call_count,2)
        self.assertEqual(saved.call_args.kwargs['task_context']['task_type'],'review')
