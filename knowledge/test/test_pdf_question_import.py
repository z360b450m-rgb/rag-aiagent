import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError

from knowledge.services import pdf_question_import as service
from knowledge.api import pdf_question_import_router as api
from knowledge.test.fixtures.pdf_question_draft_v1_contract import ParsedDraft


class Bitmap:
    def to_pil(self):return Image.new('RGB',(2000,2000),'white')
    def close(self):pass


class Renderer:
    def __getitem__(self,key):return self
    def render(self,**kwargs):return Bitmap()
    def close(self):pass


class StructureTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(patch.stopall)
        self.temp=TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.source=self.root/'source.pdf'
        self.source.write_bytes(b'%PDF-1.7\nfixture')
        self.content=self.root/'source_content_list.json'
        self.middle=self.root/'source_middle.json'
        (self.root/'images').mkdir()
        (self.root/'images'/'figure.jpg').write_bytes(b'fixture-image')
        self.pages=[SimpleNamespace(width=1000,height=1000,chars=[],images=[]) for _ in range(3)]
        doc=MagicMock()
        doc.pages=self.pages
        doc.__enter__.return_value=doc
        patch.object(service.pdfplumber,'open',return_value=doc).start()
        patch.object(service.pdfium,'PdfDocument',return_value=Renderer()).start()

    def block(self,text='',kind='text',page=1,bbox=None,**extra):
        return dict(type=kind,text=text,page_idx=page,bbox=bbox or [50,100,900,130],**extra)

    def parse(self,blocks,version='3.4.5',layout=None):
        self.content.write_text(json.dumps(blocks,ensure_ascii=False),encoding='utf-8')
        self.middle.write_text(json.dumps({'_version_name':version,'_backend':'hybrid',
            'pdf_info':layout or [{'para_blocks':[],'page_size':[1000,1000]} for _ in range(3)]}),encoding='utf-8')
        return service.structure_pdf(self.source,self.content,'fixture.pdf')

    def test_cross_page_figure_and_options_stay_with_question(self):
        blocks=[self.block('4. Choose the best pattern',bbox=[50,900,900,920]),
            self.block(kind='image',page=2,img_path='images/figure.jpg',bbox=[100,150,600,400]),
            self.block('A.A\nB.B\nC.C\nD.D',kind='list',page=2,list_items=['A.A','B.B','C.C','D.D']),
            self.block('5. Choose another pattern',page=2),
            self.block('A.first\nB.second',kind='list',page=2,list_items=['A.first','B.second'])]
        result=self.parse(blocks)
        self.assertEqual(len(result['questions']),2)
        first=result['questions'][0]
        self.assertEqual(first['source_pages'],[2,3])
        self.assertEqual(len(first['asset_keys']),1)
        self.assertEqual([o['key'] for o in first['options']],list('ABCD'))
        self.assertEqual(first['correct_answer'],'')
        self.assertEqual(result['groups'],[])

    def test_native_positions_repair_misplaced_number_without_changing_source_words(self):
        text='1. Original source question?'
        self.pages[1].chars=[dict(text=c,x0=50+i*12,x1=62+i*12,top=105,bottom=120) for i,c in enumerate(text)]
        result=self.parse([self.block('Original source question?1.',bbox=[40,100,600,130]),
            self.block(kind='list',list_items=['A.first','B.second'],bbox=[50,160,600,210])])
        self.assertEqual(result['questions'][0]['source_number'],'1')
        self.assertEqual(result['questions'][0]['stem'],'Original source question?')

    def test_text_material_and_chart_caption_material_form_groups(self):
        blocks=[self.block('阅读以下材料，回答1—2题。'),self.block('这是共同文章。'),
            self.block('1. 作者的观点是什么？'),self.block(kind='list',list_items=['A.观点一','B.观点二']),
            self.block('2. 根据上文，选择正确表述。'),self.block(kind='list',list_items=['A.表述一','B.表述二']),
            self.block(kind='chart',img_path='images/figure.jpg',chart_caption=['（二）','公园绿地年度统计'],content='公园绿地年度统计'),
            self.block('3. 表中公园绿地如何变化？'),self.block(kind='list',list_items=['A.上升','B.下降']),
            self.block('4. 公园绿地年度统计的增量是多少？',page=2),self.block(kind='list',page=2,list_items=['A.一个','B.两个'])]
        result=self.parse(blocks)
        self.assertEqual([g['question_keys'] for g in result['groups']],[['q1','q2'],['q3','q4']])
        self.assertTrue(all(g['decision']=='suggested' for g in result['groups']))
        self.assertIn('这是共同文章',result['groups'][0]['material_text'])
        self.assertNotIn('近似0.8',result['groups'][1]['material_text'])

    def test_implicit_article_is_preserved_and_uncertain_group_requires_review(self):
        blocks=[self.block('文章内容没有显式的共同材料指令，但原文必须保留。'),self.block('1. Which answer?'),
                self.block(kind='list',list_items=['A.first','B.second']),self.block('2. Another question?'),
                self.block(kind='list',list_items=['A.first','B.second'])]
        result=self.parse(blocks)
        self.assertEqual(result['groups'][0]['decision'],'candidate')
        self.assertTrue(result['groups'][0]['warnings'])
        single=self.parse(blocks[:3])
        self.assertEqual(single['groups'],[])
        self.assertIn('文章内容',single['questions'][0]['stem'])
        self.assertIsNone(single['questions'][0]['group_key'])

    def test_explicit_material_range_does_not_capture_following_independent_question(self):
        result=self.parse([self.block('阅读以下材料，回答1—2题。'),self.block('共同文章。'),
            self.block('1. 作者的观点是什么？'),self.block(kind='list',list_items=['A.一','B.二']),
            self.block('2. 文中的观点是什么？'),self.block(kind='list',list_items=['A.一','B.二']),
            self.block('3. 独立题目。'),self.block(kind='list',list_items=['A.一','B.二'])])
        self.assertEqual(result['groups'][0]['question_keys'],['q1','q2'])
        self.assertIsNone(result['questions'][2]['group_key'])

    def test_numbered_question_is_not_material_instruction_and_inline_options_are_kept(self):
        result=self.parse([self.block('阅读以下材料，回答1—2题。'),self.block('共同文章。'),
            self.block('1. 根据材料回答下列问题。\nA.观点一\nB.观点二'),
            self.block('解析：第一步说明。'),self.block('第二步推导。'),
            self.block('2. 作者的观点是什么？\nA.观点一\nB.观点二')])
        self.assertEqual(len(result['groups']),1)
        self.assertEqual(len(result['questions']),2)
        self.assertEqual([o['key'] for o in result['questions'][0]['options']],['A','B'])
        self.assertNotIn('第二步',result['questions'][0]['stem'])
        self.assertIn('第二步',result['questions'][0]['explanation'])

    def test_source_image_expands_crop_to_preserve_axis_labels_and_original_values(self):
        self.pages[1].images=[{'x0':100,'top':150,'x1':600,'bottom':450}]
        blocks=[self.block('1. Compare the trend'),self.block(kind='chart',img_path='images/figure.jpg',
                bbox=[100,150,600,350],chart_caption=['第1年','第2年'],content='| X | Y |\n| 1 | ~0.8 |'),
                self.block(kind='list',list_items=['A.first','B.second'])]
        result=self.parse(blocks)
        self.assertGreaterEqual(result['assets'][0]['bbox'][3],450)
        self.assertNotIn('~0.8',result['questions'][0]['stem'])

    def test_central_answers_are_not_new_questions_and_unknown_protocol_is_rejected(self):
        blocks=[self.block('1. First question'),self.block(kind='list',list_items=['A.first','B.second']),
                self.block('参考答案'),self.block('1.B')]
        result=self.parse(blocks)
        self.assertEqual(len(result['questions']),1)
        self.assertEqual(result['questions'][0]['correct_answer'],'B')
        with self.assertRaisesRegex(ValueError,'输出协议'):self.parse(blocks,version='4.0.0')

    def test_exported_answer_heading_and_numbered_explanation_merge_into_one_question(self):
        result=self.parse([self.block('第1组 · 第1小题（原116题）'),
            self.block('2024年国考 · 中型灌区与节水改造'), self.block('题目'),
            self.block('116. 哪个省份的比值最大？（）\nA.山西 B.河南 C.湖北 D.江西'),
            self.block('答案与解析 · B'),
            self.block('116.【答案】B。解析：本题考查比值比较。'),
            self.block('第一步：查找相关材料。'),
            self.block('第二步：根据公式计算。',page=2)])
        self.assertEqual(len(result['questions']),1)
        q=result['questions'][0]
        self.assertEqual(q['stem'],'哪个省份的比值最大？（）')
        self.assertEqual([o['text'] for o in q['options']],['山西','河南','湖北','江西'])
        self.assertEqual(q['correct_answer'],'B')
        self.assertEqual(q['answer_status'],'provided')
        self.assertIn('本题考查比值比较',q['explanation'])
        self.assertIn('第二步',q['explanation'])
        self.assertEqual(q['source_pages'],[2,3])
        self.assertEqual(q['warnings'],[])
        self.assertTrue(q['field_sources']['correct_answer'])
        self.assertEqual(q['field_sources']['explanation'][-1]['page_number'],3)

    def test_single_layout_block_can_contain_question_options_answer_and_next_question(self):
        result=self.parse([self.block('135. 贸易顺差约为多少？（）\nA.808\nB.1006\n'
            '答案与解析 · A\n135.【答案】A。解析：本题考查基期和差。\n'
            '第一步：查找材料。\n136. 接下来选择哪项？（）\nA.甲\nB.乙')])
        self.assertEqual(len(result['questions']),2)
        first,second=result['questions']
        self.assertEqual(first['correct_answer'],'A')
        self.assertEqual(first['stem'],'贸易顺差约为多少？（）')
        self.assertIn('第一步',first['explanation'])
        self.assertEqual(second['stem'],'接下来选择哪项？（）')
        self.assertEqual(second['correct_answer'],'')

    def test_inline_fields_multiselect_and_reasoning_options_do_not_pollute_stem(self):
        result=self.parse([self.block('1. 选择正确选项？\nA.甲\nB.乙\nC.丙'),
            self.block('我的答案：B；正确答案：A、C。解析：需要比较。'),
            self.block('A. 甲符合要求。\nB. 乙不符合要求。'),
            self.block('1. 代入公式求值。'), self.block('2. 新题？\nA.一\nB.二')])
        first,second=result['questions']
        self.assertEqual(first['student_answer'],'B')
        self.assertEqual(first['correct_answer'],'AC')
        self.assertEqual(len(first['options']),3)
        self.assertIn('A. 甲符合要求',first['explanation'])
        self.assertIn('1. 代入公式',first['explanation'])
        self.assertNotIn('公式',second['stem'])

    def test_central_answers_keep_explanation_and_close_at_next_question_section(self):
        result=self.parse([self.block('1. 甲问题？\nA.甲\nB.乙'),
            self.block('2. 乙问题？\nA.甲\nB.乙'),self.block('参考答案与解析'),
            self.block('1.B\n2.【答案】A。解析：原文推导。'),
            self.block('跨页推导。',page=2),self.block('题目',page=2),
            self.block('3. 新问题？\nA.甲\nB.乙',page=2)])
        self.assertEqual(len(result['questions']),3)
        self.assertEqual([q['correct_answer'] for q in result['questions']],['B','A',''])
        self.assertIn('跨页推导',result['questions'][1]['explanation'])
        self.assertEqual(result['questions'][2]['stem'],'新问题？')

    def test_central_answer_headings_with_colon_or_brackets_accept_bare_numbered_keys(self):
        for heading in ('参考答案：','【参考答案】','答案与解析：'):
            with self.subTest(heading=heading):
                result=self.parse([self.block('1. 甲问题？\nA.甲\nB.乙'),
                    self.block('2. 乙问题？\nA.甲\nB.乙'),self.block(heading),self.block('1.B\n2.A')])
                self.assertEqual(len(result['questions']),2)
                self.assertEqual([q['correct_answer'] for q in result['questions']],['B','A'])

    def test_graphical_choice_keeps_combined_option_image_and_answer(self):
        result=self.parse([self.block('1. 以下折线图中最能反映变化趋势的是（）。'),
            self.block(kind='image',img_path='images/figure.jpg'),self.block('答案与解析 · B'),
            self.block('1.【答案】B。解析：图形比较。')])
        q=result['questions'][0]
        self.assertEqual(q['kind'],'choice')
        self.assertEqual(q['correct_answer'],'B')
        self.assertEqual(len(q['asset_keys']),1)
        self.assertEqual(q['asset_roles'][q['asset_keys'][0]],'question')

    def test_combined_option_layout_is_explicit_image_mode_without_invented_option_letters(self):
        regions=[{'bbox':[0,0,.45,.45]},{'bbox':[.55,0,1,.45]},
                 {'bbox':[0,.55,.45,1]},{'bbox':[.55,.55,1,1]}]
        layout=[{'para_blocks':[],'page_size':[1000,1000]} for _ in range(3)]
        layout[1]['para_blocks']=[{'type':'image','bbox':[100,150,600,400],'sub_images':regions}]
        result=self.parse([self.block('130. 以下折线图中最能反映变化趋势的是（）。'),
            self.block(kind='image',img_path='images/figure.jpg',bbox=[100,150,600,400]),
            self.block('答案与解析 · B')],layout=layout)
        q=result['questions'][0]
        self.assertEqual(q['option_mode'],'image')
        self.assertEqual(q['options'],[])
        self.assertEqual(q['correct_answer'],'B')
        self.assertEqual(len(q['asset_keys']),1)
        ParsedDraft.model_validate(service.draft_v1_payload(result))

    def test_arbitrary_diagram_or_explanation_image_does_not_become_graphical_options(self):
        regions=[{'bbox':[0,0,.45,.45]},{'bbox':[.55,0,1,.45]}]
        layout=[{'para_blocks':[],'page_size':[1000,1000]} for _ in range(3)]
        layout[1]['para_blocks']=[{'type':'image','bbox':[100,150,600,400],'sub_images':regions}]
        for stem, prefix in (('1. 根据实验图计算结果？',''),
                             ('1. 以下折线图中最能反映趋势的是（）。','解析：原图推导。')):
            with self.subTest(stem=stem):
                blocks=[self.block(stem)]
                if prefix:blocks.append(self.block(prefix))
                blocks.append(self.block(kind='image',img_path='images/figure.jpg',bbox=[100,150,600,400]))
                result=self.parse(blocks,layout=layout)
                self.assertEqual(result['questions'][0]['option_mode'],'text')

    def test_duplicate_numbers_in_different_export_groups_do_not_share_answers(self):
        result=self.parse([self.block('第1组 · 第1小题（原116题）'),
            self.block('116. 第一年问题？\nA.甲\nB.乙'),
            self.block('116.【答案】B。解析：第一年解析。'),
            self.block('第2组 · 第1小题（原116题）'),
            self.block('116. 第二年问题？\nA.甲\nB.乙'),
            self.block('116.【答案】A。解析：第二年解析。')])
        self.assertEqual(len(result['questions']),2)
        first,second=result['questions']
        self.assertEqual(first['correct_answer'],'B')
        self.assertEqual(second['correct_answer'],'A')
        self.assertNotIn('第二年',first['explanation'])
        self.assertNotEqual(first['source_scope'],second['source_scope'])

    def test_scope_headers_at_page_end_are_read_before_answers_and_preserve_cross_page_state(self):
        result=self.parse([self.block('1. 第一年问题？\nA.甲\nB.乙',page=0),
            self.block('答案与解析 · B',page=0),self.block('第1组 · 第一组',kind='header',page=0),
            self.block('跨页解析续文。',page=1),self.block('第1组 · 第一组',kind='header',page=1),
            self.block('1. 第二年问题？\nA.甲\nB.乙',page=2),self.block('参考答案',page=2),
            self.block('1.B',page=2),self.block('第2组 · 第二组',kind='header',page=2)])
        first,second=result['questions']
        self.assertIn('跨页解析续文',first['explanation'])
        self.assertEqual(second['correct_answer'],'B')
        self.assertEqual(second['source_scope']['export_group'],'2')
        self.assertEqual(result['unassigned_blocks'],[])

    def test_ambiguous_or_orphan_answers_are_preserved_without_creating_fake_questions(self):
        result=self.parse([self.block('1. 第一题？\nA.甲\nB.乙'),
            self.block('1. 同号另一题？\nA.甲\nB.乙'),self.block('参考答案'),
            self.block('1.【答案】B。解析：不能猜归属。'),
            self.block('这段也属于未归属解析。'),
            self.block('9.【答案】A。解析：缺少题目。'),
            self.block('题目'),self.block('2. 正常新题？\nA.甲\nB.乙')])
        self.assertEqual(len(result['questions']),3)
        self.assertTrue(all(not q['correct_answer'] for q in result['questions']))
        self.assertEqual(len(result['unassigned_blocks']),3)
        self.assertIn('缺少唯一',result['unassigned_blocks'][0]['reason'])
        self.assertTrue(any('答案/解析待核对' in notice for notice in result['notices']))
        self.assertNotIn('不能猜',result['questions'][1]['stem'])

    def test_conflicting_and_invalid_answers_warn_and_keep_original_evidence(self):
        result=self.parse([self.block('1. 问题？\nA.甲\nB.乙'),
            self.block('答案与解析 · A'),self.block('1.【答案】B。解析：有冲突。'),
            self.block('2. 另一问题？\nA.甲\nB.乙'),self.block('【参考答案】D')])
        first,second=result['questions']
        self.assertEqual(first['correct_answer'],'A')
        self.assertEqual(first['answer_candidates']['correct_answer'],['A','B'])
        self.assertIn('原文答案存在冲突，请核对',first['warnings'])
        self.assertIn('原文答案与选项不匹配，请核对',second['warnings'])

    def test_subjective_answer_and_question_word_answer_are_preserved(self):
        result=self.parse([self.block('1. 请说明答案是否唯一？'),
            self.block('【参考答案】不唯一，需要说明条件。'),
            self.block('条件一：参数为正。',page=2),
            self.block('【解析】分情况讨论。',page=2),self.block('继续讨论。',page=2)])
        q=result['questions'][0]
        self.assertEqual(q['kind'],'free_response')
        self.assertEqual(q['stem'],'请说明答案是否唯一？')
        self.assertEqual(q['correct_answer'],'不唯一，需要说明条件。\n条件一：参数为正。')
        self.assertIn('继续讨论',q['explanation'])
        self.assertEqual(q['warnings'],[])

    def test_unassigned_answer_image_does_not_leak_into_shared_material(self):
        result=self.parse([self.block('阅读以下材料，回答1—2题。'),self.block('共同材料。'),
            self.block('1. 问题？\nA.甲\nB.乙'),self.block('9.【答案】A。解析：未知题号。'),
            self.block(kind='image',img_path='images/figure.jpg')])
        self.assertEqual(len(result['questions']),1)
        self.assertEqual(result['questions'][0]['asset_keys'],[])
        self.assertEqual(result['groups'][0]['asset_keys'],[])
        self.assertEqual(len(result['unassigned_blocks'][-1]['asset_keys']),1)

    def test_real_parse_http_response_matches_strict_receiver_and_saves_diagnostics(self):
        raw=self.parse([self.block('1. 问题？\nA.甲\nB.乙'),
            self.block('答案与解析 · A'),self.block('1.【答案】B。解析：答案有冲突。'),
            self.block(kind='image',img_path='images/figure.jpg'),
            self.block('9.【答案】A。解析：缺少题目。')])
        # 重现上一版扩展字段触发接收端 extra_forbidden 的实际问题。
        with self.assertRaises(ValidationError):
            ParsedDraft.model_validate(raw)
        app=FastAPI()
        app.include_router(api.router)
        with patch.dict(os.environ,{'PDF_QUESTION_IMPORT_WORK_DIR':str(self.root/'jobs')}), \
             patch.object(api,'verified_owner',return_value='alice'), \
             patch.object(service,'validate_pdf',return_value=3), \
             patch.object(service,'run_mineru',return_value=self.content), TestClient(app) as client:
            response=client.post('/question-import/parse',headers={'Authorization':'Bearer valid'},
                files={'file':('fixture.pdf',self.source.read_bytes())})
        self.assertEqual(response.status_code,200,response.text)
        payload=response.json()
        draft=ParsedDraft.model_validate(payload)
        self.assertEqual(len(draft.questions),1)
        self.assertEqual(draft.questions[0].correct_answer,'A')
        self.assertIn('答案有冲突',draft.questions[0].explanation)
        self.assertIn('原文答案存在冲突，请核对',draft.questions[0].warnings)
        self.assertNotIn('unassigned_blocks',payload)
        for key in ('source_scope','field_sources','answer_candidates','asset_roles'):
            self.assertNotIn(key,payload['questions'][0])
        diagnostics_files=list((self.root/'jobs').rglob('structure_diagnostics.json'))
        self.assertEqual(len(diagnostics_files),1)
        diagnostics=json.loads(diagnostics_files[0].read_text(encoding='utf-8'))
        self.assertEqual(diagnostics['source_sha256'],payload['source_sha256'])
        self.assertTrue(diagnostics['questions'][0]['field_sources'])
        self.assertEqual(diagnostics['questions'][0]['answer_candidates']['correct_answer'],['A','B'])
        self.assertTrue(diagnostics['questions'][0]['asset_roles'])
        self.assertEqual(len(diagnostics['unassigned_blocks']),1)

    def test_v1_notice_limit_does_not_drop_full_diagnostics(self):
        raw=self.parse([self.block('1. 问题？\nA.甲\nB.乙')])
        raw['notices']=[f'待核对 {index}' for index in range(40)]
        payload=service.draft_v1_payload(raw)
        ParsedDraft.model_validate(payload)
        self.assertEqual(len(payload['notices']),30)
        self.assertIn('11 条',payload['notices'][-1])
        self.assertEqual(len(raw['notices']),40)
        service._save_structure_diagnostics(self.root,raw)
        diagnostics=json.loads((self.root/'structure_diagnostics.json').read_text(encoding='utf-8'))
        self.assertEqual(len(diagnostics['notices']),40)

    def test_mineru_command_uses_installed_protocol_and_isolated_proxy(self):
        output=self.root/'output'
        output.mkdir()
        final=output/'source_content_list.json'
        final.write_text('[]')
        process=MagicMock()
        process.wait.return_value=0
        with patch.object(service.subprocess,'Popen',return_value=process) as run:
            self.assertEqual(service.run_mineru(self.source,output),final)
        command=run.call_args.args[0]
        self.assertNotIn('--source',command)
        self.assertIn('--effort',command)
        self.assertIn('127.0.0.1',run.call_args.kwargs['env']['NO_PROXY'])


class ParseApiTests(unittest.TestCase):
    def test_cancellation_is_owner_scoped_and_prevents_late_start(self):
        from uuid import uuid4
        app=FastAPI()
        app.include_router(api.router)
        job_id=str(uuid4())
        with TemporaryDirectory() as temp, patch.dict(os.environ,{'PDF_QUESTION_IMPORT_WORK_DIR':temp}), \
             patch.object(api,'verified_owner',side_effect=lambda header: header.removeprefix('Bearer ')), \
             patch.object(api,'parse_pdf_questions',return_value={'ok':True}) as parse, TestClient(app) as client:
            cancelled=client.post(f'/question-import/{job_id}/cancel',headers={'Authorization':'Bearer alice'})
            self.assertEqual(cancelled.status_code,200)
            response=client.post('/question-import/parse',data={'job_id':job_id},
                headers={'Authorization':'Bearer alice'},files={'file':('x.pdf',b'%PDF-fixture')})
            self.assertEqual(response.status_code,409)
            parse.assert_not_called()
            response=client.post('/question-import/parse',data={'job_id':job_id},
                headers={'Authorization':'Bearer bob'},files={'file':('x.pdf',b'%PDF-fixture')})
            self.assertEqual(response.status_code,200)
            # The callback observes a later cancellation from another request/process.
            check=parse.call_args.kwargs['cancel_check']
            check()
            client.post(f'/question-import/{job_id}/cancel',headers={'Authorization':'Bearer bob'})
            with self.assertRaises(service.PdfParseCancelled):check()

    def test_parse_api_authenticates_and_rejects_invalid_files_before_model(self):
        app=FastAPI()
        app.include_router(api.router)
        def owner(header):
            if header!='Bearer valid':raise HTTPException(401,'登录无效')
            return 'alice'
        with TemporaryDirectory() as temp, patch.dict(os.environ,{'PDF_QUESTION_IMPORT_WORK_DIR':temp}), \
             patch.object(api,'verified_owner',side_effect=owner), patch.object(api,'parse_pdf_questions',return_value={'ok':True}) as parse, \
             TestClient(app) as client:
            self.assertEqual(client.post('/question-import/parse',files={'file':('x.pdf',b'%PDF-fixture')}).status_code,401)
            self.assertEqual(client.post('/question-import/parse',headers={'Authorization':'Bearer valid'},files={'file':('x.txt',b'text')}).status_code,422)
            self.assertEqual(client.post('/question-import/parse',headers={'Authorization':'Bearer valid'},files={'file':('x.pdf',b'')}).status_code,422)
            response=client.post('/question-import/parse',headers={'Authorization':'Bearer valid'},files={'file':('../../x.pdf',b'%PDF-fixture')})
            self.assertEqual(response.status_code,200,response.text)
            self.assertEqual(parse.call_args.args[2],'x.pdf')


if __name__=='__main__':unittest.main()
