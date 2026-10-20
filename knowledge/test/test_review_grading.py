import json
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from knowledge.services import review_grading as module


def criterion(verdict, student='', ref='', feedback='关键步骤与参考一致'):
    return {'verdict': verdict, 'student_evidence': [student] if student else [],
            'reference_evidence': [ref] if ref else [], 'feedback': feedback}


class GradingTests(unittest.TestCase):
    def setUp(self):
        self.item = {'id': 'entry', 'question': '解方程 x+1=2', 'correct_answer': '两边减去1，x=1',
                     'material': '', 'tags': ['方程'], 'content_truncated': False, 'has_visual_content': False}
        self.model = MagicMock()
        self.patch = patch.object(module, 'get_llm_client', return_value=self.model)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def result(self, answer='correct', explanation='valid', answer_text='x=2-1=1', reason=''):
        self.model.invoke.return_value = SimpleNamespace(content=json.dumps({
            'answer': criterion(answer, answer_text, 'x=1'),
            'explanation': criterion(explanation, reason or answer_text, '两边减去1')}))
        return module.grade_answer(self.item, answer_text, reason)

    def test_clear_reason_in_first_answer_finishes_without_followup(self):
        result = self.result()
        self.assertEqual(result['status'], 'final')
        self.assertTrue(result['is_correct'])
        self.assertFalse(result['followup_question'])
        model_options = module.get_llm_client.call_args.kwargs
        self.assertEqual(model_options['max_retries'], 0)
        self.assertEqual(model_options['timeout_seconds'], 25)

    def test_bare_correct_answer_needs_reason_even_if_model_invents_reason(self):
        for text in ('x=1', '1', 'A', '选项：A'):
            result = self.result(answer_text=text)
            self.assertEqual(result['status'], 'awaiting_explanation')
            self.assertIsNone(result['is_correct'])
            self.assertNotIn('两边减去1', result['comment'])
        result = self.result(answer_text='x=1', reason='等式两边减去1得到x=1')
        self.assertTrue(result['is_correct'])

    def test_final_answer_and_reason_are_independent(self):
        result = self.result(explanation='invalid', answer_text='x=1', reason='我认为加1仍然等于原数')
        self.assertEqual(result['status'], 'final')
        self.assertFalse(result['is_correct'])
        result = self.result(answer='incorrect', answer_text='x=3，因此先减去1')
        self.assertFalse(result['is_correct'])

    def test_missing_reason_and_uncertainty_never_become_incorrect_record(self):
        self.model.invoke.return_value.content = json.dumps({'answer': criterion('incorrect', 'x=3', 'x=1'),
                                                            'explanation': criterion('missing')})
        result = module.grade_answer(self.item, 'x=3')
        self.assertEqual(result['status'], 'awaiting_explanation')
        self.assertIsNone(result['is_correct'])
        self.assertEqual(self.result(explanation='uncertain')['status'], 'needs_review')

    def test_wrong_explanation_is_complete_and_does_not_require_correction(self):
        for answer in ('correct', 'incorrect'):
            for reason in ('我不清楚', '我认为加1仍然等于原数'):
                result = self.result(answer=answer, explanation='invalid', answer_text='x=3', reason=reason)
                self.assertEqual(result['status'], 'final')
                self.assertFalse(result['is_correct'])
                self.assertFalse(result['followup_question'])
        for answer in ('correct', 'incorrect'):
            self.assertEqual(self.result(answer=answer, explanation='uncertain', reason='一种暂不能判断的方法')['status'], 'needs_review')

    def test_unfounded_quotes_invalid_output_missing_reference_and_model_failure(self):
        for data in ({'answer': criterion('correct', '他人的作答', 'x=1'),
                      'explanation': criterion('valid', 'x=2-1=1', '两边减去1')},
                     {'answer': criterion('correct', 'x=2-1=1', '未提供的参考答案'),
                      'explanation': criterion('valid', 'x=2-1=1', '两边减去1')},
                     {'is_correct': True},
                     {'answer': criterion('valid'), 'explanation': criterion('correct')}):
            self.model.invoke.return_value.content = json.dumps(data)
            result = module.grade_answer(self.item, 'x=2-1=1')
            self.assertEqual(result['status'], 'needs_review')
            self.assertIsNone(result['is_correct'])
        self.model.invoke.side_effect = RuntimeError('offline')
        self.assertEqual(module.grade_answer(self.item, 'x=2-1=1')['status'], 'needs_review')
        self.model.reset_mock()
        for key, value in [('correct_answer', ''), ('content_truncated', True), ('has_visual_content', True)]:
            item = {**self.item, key: value}
            self.assertEqual(module.grade_answer(item, 'x=2-1=1')['status'], 'needs_review')
        self.model.invoke.assert_not_called()
