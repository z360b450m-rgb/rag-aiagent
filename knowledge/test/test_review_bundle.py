import json
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import httpx
from fastapi.testclient import TestClient

from knowledge.services import review_bundle as module
from knowledge.test.test_review_plan import candidate
from knowledge.processor.query_process.node.review_plan_node import Candidate
from knowledge.api import review_bundle_router as api
from knowledge.api.query_router import create_app


class BundleTests(unittest.TestCase):
    def setUp(self):
        self.anchor = Candidate.model_validate(candidate('anchor')).model_dump()
        self.rows = [Candidate.model_validate(candidate(ident)).model_dump() for ident in ('related', 'transfer', 'unrelated')]
        self.relations = {'items': [
            {'index':1, 'relation':'same_concept', 'anchor_evidence':['解方程'], 'candidate_evidence':['解方程'], 'reason':'都要求运用方程求解方法'},
            {'index':2, 'relation':'transfer', 'anchor_evidence':['移项得 x=1'], 'candidate_evidence':['移项得 x=1'], 'reason':'同一变形方法的迁移应用'},
            {'index':3, 'relation':'unrelated', 'anchor_evidence':[], 'candidate_evidence':[], 'reason':'没有关联'}]}
        self.model = MagicMock()
        self.model.invoke.return_value = SimpleNamespace(content=json.dumps(self.relations))
        def respond(prompt):
            content = self.model.invoke.return_value.content
            if '【候选题】' in prompt:
                candidates = json.loads(prompt.split('【候选题】',1)[1])
                mapping = {int(item['question'].rsplit('\n第',1)[1].split('小题')[0]):item['index'] for item in candidates}
                data = json.loads(content)
                data['items'] = [{**item,'index':mapping[item['index']]} for item in data['items'] if item['index'] in mapping]
                content = json.dumps(data)
            return SimpleNamespace(content=content)
        self.model.invoke.side_effect = respond
        patcher = patch.object(module, 'get_llm_client', return_value=self.model)
        patcher.start()
        self.addCleanup(patcher.stop)
        def ranking(rows):
            for index, row in enumerate(rows):
                row['importance_assessment'] = {'importance':'ordinary','evidence':['解方程'],'reason':'单项练习'}
                row['priority_score'] = index
            return sorted(rows,key=lambda row:-row['priority_score']), 'complete'
        patcher = patch.object(module.ReviewPlanNode, '_rerank', side_effect=ranking)
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_bundle(self, limit=10):
        self.model.invoke.return_value.content = json.dumps(self.relations)
        rows=[{**row,'question':row['question']+f'\n第{index}小题'} for index,row in enumerate(self.rows,1)]
        return module.assemble_bundle(self.anchor, [self.anchor]+rows, limit)

    def test_anchor_first_three_recalled_and_verified_relations_override_fallback(self):
        result = self.run_bundle()
        self.assertEqual([item['entry_id'] for item in result['items']], ['anchor','unrelated','transfer','related'])
        self.assertEqual(result['related_count'],2)
        self.assertEqual(result['items'][1]['relation']['relation'],'recalled')
        self.assertEqual(result['items'][2]['relation']['relation'],'transfer')
        self.assertTrue(all('correct_answer' not in item for item in result['items']))
        self.assertTrue(all(len(item['source_fingerprint'])==64 for item in result['items']))

    def test_false_quotes_truncation_bad_indexes_and_model_failure_keep_three_recalled(self):
        self.relations['items'][0]['anchor_evidence'] = ['未提供的概念']
        self.rows[1]['content_truncated'] = True
        result = self.run_bundle()
        self.assertEqual(len(result['items']),4)
        self.assertEqual(result['related_count'],0)
        self.assertTrue(all(item['relation']['relation']=='recalled' for item in result['items'][1:]))
        self.relations['items'][1]['index'] = 1
        self.assertEqual(self.run_bundle()['relation_status'],'unavailable')
        self.model.invoke.side_effect = RuntimeError('offline')
        result = self.run_bundle()
        self.assertEqual(len(result['items']),4)
        self.assertEqual(result['related_count'],0)

    def test_three_recalled_are_retained_when_verified_extras_exceed_ten(self):
        self.rows = [Candidate.model_validate(candidate(str(index))).model_dump() for index in range(15)]
        self.relations['items'] = [dict(self.relations['items'][0],index=index,
            relation='unrelated' if index <= 3 else 'same_concept') for index in range(1,16)]
        result = self.run_bundle()
        ids = [item['entry_id'] for item in result['items']]
        self.assertEqual(len(ids),10)
        self.assertEqual(ids[0],'anchor')
        self.assertTrue({'0','1','2'} <= set(ids))
        self.assertEqual(len(set(ids)),10)
        self.assertEqual(result['related_count'],12)
        self.assertEqual(len(self.run_bundle(limit=4)['items']),4)

    def test_only_baseline_is_kept_when_other_candidates_are_unrelated(self):
        self.rows += [Candidate.model_validate(candidate('extra')).model_dump()]
        self.relations['items'] = [dict(self.relations['items'][2],index=index) for index in range(1,5)]
        result = self.run_bundle()
        self.assertEqual({item['entry_id'] for item in result['items']}, {'anchor','related','transfer','unrelated'})

    def test_forty_nine_candidates_keep_full_material_and_answer_in_each_batch(self):
        self.anchor['material']='材料正文。'*90+'原题末尾证据'
        self.rows=[Candidate.model_validate(candidate(str(index))).model_dump() for index in range(49)]
        for row in self.rows:
            row['material']='候选材料。'*90+'候选末尾证据'
            row['correct_answer']='解析步骤。'*60
        self.relations['items']=[dict(index=index,relation='same_concept',anchor_evidence=['原题末尾证据'],
            candidate_evidence=['候选末尾证据'],reason='均考查比重') for index in range(1,50)]
        result=self.run_bundle()
        self.assertEqual(result['related_count'],49)
        self.assertEqual(result['relation_status'],'complete')
        self.assertEqual(len(result['items']),10)
        self.assertEqual(self.model.invoke.call_count,7)
        for call in self.model.invoke.call_args_list:
            anchor_text,rows_text=call.args[0].split('【锚点题】')[1].split('【候选题】')
            self.assertEqual(json.loads(anchor_text)['material'],self.anchor['material'])
            for item in json.loads(rows_text):
                self.assertFalse(item['content_truncated'])
                self.assertEqual(item['material'],self.rows[0]['material'])
                self.assertEqual(item['correct_answer'],self.rows[0]['correct_answer'])

    def test_one_failed_relation_batch_keeps_other_verified_results(self):
        self.rows=[Candidate.model_validate(candidate(str(index))).model_dump() for index in range(17)]
        self.relations['items']=[dict(self.relations['items'][0],index=index) for index in range(1,18)]
        normal=self.model.invoke.side_effect
        def partial(prompt):
            candidates=json.loads(prompt.split('【候选题】',1)[1])
            if any('\n第9小题' in item['question'] for item in candidates):
                raise RuntimeError('one batch unavailable')
            return normal(prompt)
        self.model.invoke.side_effect=partial
        with self.assertLogs(module.logger,level='ERROR'):
            result=self.run_bundle()
        self.assertEqual(result['relation_status'],'partial')
        self.assertEqual(result['related_count'],9)
        self.assertEqual(len(result['items']),10)
        self.assertTrue(result['relation_warnings'])

    def test_extra_invalid_quote_does_not_erase_valid_evidence_on_both_sides(self):
        self.relations['items'][0]['anchor_evidence']=['解方程','超长引文'*40]
        self.relations['items'][0]['candidate_evidence']=['解方程','不在原文中的附加引文']
        result=self.run_bundle()
        item=next(item for item in result['items'] if item['entry_id']=='related')
        self.assertEqual(item['relation']['relation'],'same_concept')
        self.assertEqual(item['relation']['anchor_evidence'],['解方程'])
        self.assertEqual(item['relation']['candidate_evidence'],['解方程'])

    def test_long_verified_quote_is_excerpted_and_explanation_is_bounded(self):
        self.anchor['material']='完整原文证据。'*40
        self.relations['items'][0]['anchor_evidence']=[self.anchor['material']]
        self.relations['items'][0]['reason']='关联理由。'*60
        item=next(item for item in self.run_bundle()['items'] if item['entry_id']=='related')
        self.assertEqual(item['relation']['relation'],'same_concept')
        self.assertEqual(item['relation']['anchor_evidence'],[self.anchor['material'][:120]])
        self.assertLessEqual(len(item['relation']['reason']),200)

    def test_explicit_unrelated_explanation_is_not_promoted_to_verified_relation(self):
        self.relations['items'][0]['reason']='两题方法不同，因此应判定为 unrelated。'
        item=next(item for item in self.run_bundle()['items'] if item['entry_id']=='related')
        self.assertEqual(item['relation']['relation'],'recalled')

    def test_baseline_uses_real_recall_basis_without_claiming_verified_relation(self):
        self.model.invoke.side_effect=RuntimeError('offline')
        with self.assertLogs(module.logger,level='ERROR'):
            result=module.assemble_bundle(self.anchor,self.rows,recall_reasons={
                'related':'召回依据：共享比重/占比任务结构（关联待核验）'})
        item=next(item for item in result['items'] if item['entry_id']=='related')
        self.assertEqual(item['relation']['relation'],'recalled')
        self.assertIn('共享比重/占比任务结构',item['relation']['reason'])
        self.assertEqual(item['relation']['anchor_evidence'],[])

    def test_pdf_whitespace_is_restored_to_exact_source_without_changing_numbers_or_punctuation(self):
        row={**self.anchor,'question':'截至 2021 年末，数量占比 40%。'}
        quotes=['截至2021年末，数量占比40%。','截至2022年末，数量占比40%。','截至2021年末,数量占比40%。']
        evidence=module.source_evidence(quotes,row)
        self.assertEqual(evidence,[row['question']])
        self.assertTrue(module.grounded(evidence,row))
        self.anchor['question']=row['question']
        self.rows[0]['question']='2020 年，口罩出口额占比 57%。'
        self.relations['items'][0]['anchor_evidence']=[quotes[0]]
        self.relations['items'][0]['candidate_evidence']=['2020年，口罩出口额占比57%。']
        item=next(item for item in self.run_bundle()['items'] if item['entry_id']=='related')
        self.assertEqual(item['relation']['relation'],'same_concept')
        self.assertEqual(item['relation']['anchor_evidence'],[row['question']])
        self.assertEqual(item['relation']['candidate_evidence'],[self.rows[0]['question']])

    def test_small_notebook_empty_recall_and_duplicate_candidates(self):
        self.model.invoke.side_effect = RuntimeError('offline')
        for count in range(3):
            result = module.assemble_bundle(self.anchor, [self.anchor]+self.rows[:count])
            self.assertEqual(len(result['items']),count+1)
        result = module.assemble_bundle(self.anchor, [self.anchor,self.rows[0],self.rows[0],*self.rows])
        self.assertEqual(len(result['items']),4)
        with self.assertRaises(ValueError):
            module.assemble_bundle(self.anchor, self.rows, 3)
        with self.assertRaises(ValueError):
            module.assemble_bundle(self.anchor, self.rows, 11)

    def test_recall_terms_are_grounded_not_model_ids_or_unsupported_concepts(self):
        self.model.invoke.return_value.content = json.dumps({'items':[
            {'concept':'一元一次方程','terms':['方程','移项'],'evidence':'解方程'},
            {'concept':'二次函数','terms':['函数'],'evidence':'并不存在'}]})
        self.assertEqual(module.recall_terms(self.anchor),['一元一次方程','方程','移项'])
        self.anchor['has_visual_content'] = True
        self.assertEqual(module.recall_terms(self.anchor),[])

    def test_scope_and_unreliable_anchor(self):
        self.rows[0]['notebook_id'] = 'foreign'
        with self.assertRaises(ValueError): self.run_bundle()
        self.rows[0]['notebook_id'] = 'book'
        self.anchor['has_visual_content'] = True
        self.assertEqual(len(self.run_bundle()['items']),4)

    def test_api_validates_login_owned_anchor_and_candidate_scope_before_grouping(self):
        calls=[]
        mutate={'mode':'normal'}
        original=httpx.Client
        def transport(request):
            body=json.loads(request.content)
            calls.append((request.url.path,body,request.headers['authorization']))
            if request.url.path.endswith('/related-candidates'):
                filters={'notebook_ids':['book'],'entry_ids':[],'knowledge_point':'','subject':'','scope':'all','limit':50}
                rows=[self.anchor,self.rows[0]]
                if mutate['mode']=='foreign': rows=[{**self.rows[0],'notebook_id':'other'}]
            elif request.url.path.endswith('/random-candidates'):
                filters={'notebook_ids':['book'],'entry_ids':[],'knowledge_point':'','subject':'','scope':'all','limit':body['limit']}
                rows=[{**self.rows[1],'tags':[]}]
                if mutate['mode']=='broad_foreign': rows=[{**self.rows[1],'notebook_id':'other'}]
                if mutate['mode']=='random_anchor': rows=[self.anchor]
                if mutate['mode']=='random_duplicate': rows=[self.rows[0]]
            else:
                filters=body
                rows=[self.anchor] if body['entry_ids'] else [self.anchor,{**self.rows[1],'tags':[]}]
                if mutate['mode']=='bad_anchor': rows=[self.rows[0]]
                if mutate['mode']=='broad_foreign' and not body['entry_ids']: rows=[{**self.rows[0],'notebook_id':'other'}]
            data=dict(source='mysql',timezone='Asia/Shanghai',as_of='2026-10-14T10:00:00+08:00',filters=filters,
                      total_count=len(rows),candidate_limit=filters['limit'],truncated=False,items=rows,ranking_version='review-v2',definitions={})
            return httpx.Response(200,json=data)
        with TestClient(create_app()) as client:
            self.assertEqual(client.post('/review/bundle',json={'entry_id':'anchor'}).status_code,401)
            self.assertEqual(client.post('/review/bundle',json={'entry_id':'anchor','entry_ids':['other']}).status_code,422)
            with patch.object(api,'verified_owner',return_value='alice'), \
                 patch.object(api,'semantic_recall',return_value=([], {'hydrated_count':0}, {})), \
                 patch.object(api.httpx,'Client',side_effect=lambda **kw:original(transport=httpx.MockTransport(transport),**kw)), \
                 patch.object(api,'recall_terms',return_value=['方程']), \
                 patch.object(api,'assemble_bundle',return_value={'items':[]}) as grouped:
                response=client.post('/review/bundle',json={'entry_id':'anchor','limit':4},headers={'Authorization':'Bearer token'})
                self.assertEqual(response.status_code,200,response.text)
                self.assertEqual(calls[1][1],{'anchor_entry_id':'anchor','concepts':['方程'],'limit':50})
                self.assertTrue(all(token=='Bearer token' for _,_,token in calls))
                self.assertEqual(calls[2][0],'/api/review-agent/random-candidates')
                self.assertEqual(calls[2][1],{'anchor_entry_id':'anchor','exclude_entry_ids':['related'],'limit':2})
                self.assertEqual(grouped.call_args.args[2],4)
                self.assertEqual({row['id'] for row in grouped.call_args.args[1]}, {'related','transfer'})
                self.assertIn('随机补充',grouped.call_args.kwargs['recall_reasons']['transfer'])
                response=client.post('/review/bundle',json={'entry_id':'anchor'},headers={'Authorization':'Bearer token'})
                self.assertEqual(response.status_code,200,response.text)
                self.assertEqual(grouped.call_args.args[2],10)
                for mode in ('foreign','bad_anchor','broad_foreign','random_anchor','random_duplicate'):
                    mutate['mode']=mode
                    grouped.reset_mock()
                    self.assertEqual(client.post('/review/bundle',json={'entry_id':'anchor'},headers={'Authorization':'Bearer token'}).status_code,502)
                    grouped.assert_not_called()

    def test_api_empty_related_candidates_randomly_fills_three_or_available_count(self):
        original=httpx.Client
        calls=[]
        available={'count':3}
        def transport(request):
            body=json.loads(request.content)
            calls.append((request.url.path,body))
            filters={'notebook_ids':['book'],'entry_ids':[],'knowledge_point':'','subject':'','scope':'all','limit':50}
            if request.url.path.endswith('/random-candidates'):
                filters['limit']=body['limit']
                rows=self.rows[:available['count']]
            elif request.url.path.endswith('/related-candidates'):
                rows=[]
            else:
                filters=body
                rows=[self.anchor]
            return httpx.Response(200,json=dict(source='mysql',timezone='Asia/Shanghai',as_of='now',filters=filters,
                total_count=len(rows),candidate_limit=filters['limit'],truncated=False,items=rows,
                ranking_version='review-v2',definitions={}))
        with TestClient(create_app()) as client, \
             patch.object(api,'verified_owner',return_value='alice'), \
             patch.object(api,'semantic_recall',return_value=([], {'hydrated_count':0}, {})), \
             patch.object(api,'recall_terms',return_value=[]), \
             patch.object(api.httpx,'Client',side_effect=lambda **kw:original(transport=httpx.MockTransport(transport),**kw)), \
             patch.object(api,'assemble_bundle',return_value={'items':[]}) as grouped:
            for count in (3,1,0):
                available['count']=count
                response=client.post('/review/bundle',json={'entry_id':'anchor'},headers={'Authorization':'Bearer token'})
                self.assertEqual(response.status_code,200,response.text)
                self.assertEqual(len(grouped.call_args.args[1]),count)
                self.assertEqual(calls[-1],('/api/review-agent/random-candidates',{
                    'anchor_entry_id':'anchor','exclude_entry_ids':[],'limit':3}))

    def test_api_prefers_semantic_order_and_hydrates_by_owned_ids_without_keyword_fallback(self):
        original=httpx.Client
        calls=[]
        ids=[row['id'] for row in reversed(self.rows)]
        def transport(request):
            filters=json.loads(request.content)
            calls.append(filters)
            by_id={row['id']:row for row in [self.anchor]+self.rows}
            rows=[by_id[ident] for ident in reversed(filters['entry_ids'])]
            return httpx.Response(200,json=dict(source='mysql',timezone='Asia/Shanghai',as_of='now',filters=filters,
                total_count=len(rows),candidate_limit=filters['limit'],truncated=False,items=rows,
                ranking_version='review-v2',definitions={}))
        with TestClient(create_app()) as client, \
             patch.object(api,'verified_owner',return_value='alice'), \
             patch.object(api,'semantic_recall',return_value=(ids, {'hydrated_count':0}, {})) as recalled, \
             patch.object(api,'recall_terms') as keywords, \
             patch.object(api.httpx,'Client',side_effect=lambda **kw:original(transport=httpx.MockTransport(transport),**kw)), \
             patch.object(api,'assemble_bundle',return_value={'items':[]}) as grouped:
            response=client.post('/review/bundle',json={'entry_id':'anchor'},headers={'Authorization':'Bearer token'})
            self.assertEqual(response.status_code,200,response.text)
            self.assertEqual([row['id'] for row in grouped.call_args.args[1]],ids)
            self.assertEqual(calls[1]['notebook_ids'],['book'])
            self.assertEqual(calls[1]['entry_ids'],ids)
            self.assertEqual(response.json()['retrieval']['hydrated_count'],3)
            self.assertEqual(recalled.call_args.args[0],'alice')
            keywords.assert_not_called()
