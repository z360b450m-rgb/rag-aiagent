"""有原文证据的双阶段判卷；最终通过与否由程序合并，不让模型直接写统计。"""
import json
import re
import logging
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from knowledge.prompts.query.review_grade_prompt import REVIEW_GRADE_PROMPT
from knowledge.utils.llm_client_util import get_llm_client

GRADE_VERSION = 'review-answer-reason-v1'
logger = logging.getLogger(__name__)


class Criterion(BaseModel):
    model_config = ConfigDict(extra='forbid')
    verdict: Literal['correct', 'incorrect', 'uncertain', 'missing', 'valid', 'invalid']
    student_evidence: list[str] = Field(default_factory=list, max_length=3)
    reference_evidence: list[str] = Field(default_factory=list, max_length=3)
    feedback: str = Field(min_length=1, max_length=600)


class Assessment(BaseModel):
    model_config = ConfigDict(extra='forbid')
    answer: Criterion
    explanation: Criterion


def uncertain(message):
    return Criterion(verdict='uncertain', feedback=message)


def _grounded(criterion, student, references):
    return (bool(criterion.student_evidence) and bool(criterion.reference_evidence) and
        all(quote.strip() and len(quote) <= 240 and quote in student for quote in criterion.student_evidence) and
        all(quote.strip() and len(quote) <= 240 and any(quote in text for text in references)
            for quote in criterion.reference_evidence))


def grade_answer(item, answer_text, explanation_text=''):
    references = [item[key] for key in ('question', 'correct_answer', 'material')]
    if (not item['question'].strip() or not item['correct_answer'].strip() or
            item['content_truncated'] or item['has_visual_content']):
        assessment = Assessment(answer=uncertain('题目或参考答案不完整，需要核对原题后再判定。'),
                                explanation=uncertain('现有材料不足以可靠评估解题依据。'))
    else:
        try:
            context = {key: item[key] for key in ('question', 'correct_answer', 'material', 'tags')}
            context.update(answer_text=answer_text, explanation_text=explanation_text)
            response = get_llm_client(temperature=0.0, response_format=True,
                timeout_seconds=25, max_retries=0).invoke(
                    REVIEW_GRADE_PROMPT.format(data=json.dumps(context, ensure_ascii=False)))
            assessment = Assessment.model_validate_json(response.content)
            if assessment.answer.verdict not in ('correct', 'incorrect', 'uncertain'):
                raise ValueError('答案判定无效')
            if assessment.explanation.verdict not in ('missing', 'valid', 'invalid', 'uncertain'):
                raise ValueError('解释判定无效')
            if assessment.answer.verdict != 'uncertain' and not _grounded(assessment.answer, answer_text, references):
                assessment.answer = uncertain('答案判断缺少可核对的作答与参考依据。')
            reasoning = explanation_text or answer_text
            if assessment.explanation.verdict in ('valid', 'invalid') and not _grounded(assessment.explanation, reasoning, references):
                assessment.explanation = uncertain('解题理由判断缺少可核对的原文依据。')
            if assessment.explanation.verdict == 'missing' and explanation_text.strip():
                assessment.explanation = uncertain('已收到理由，请补充关键推理或适用条件后再核对。')
        except Exception as exc:
            logger.warning('判卷模型或输出格式不可用：%s', type(exc).__name__)
            assessment = Assessment(answer=uncertain('判卷暂未完成，请重试或核对参考答案。'),
                                    explanation=uncertain('暂时无法可靠判断解题理由。'))
    # 常见裸答案没有展示推理；不能因模型为“x=1”补出理由而直接通过。
    bare = re.fullmatch(r'(?:选项?\s*[:：]?\s*)?(?:[A-F]|[-+]?\d+(?:\.\d+)?(?:/\d+)?|[A-Za-z]\s*=\s*[-+]?\d+(?:\.\d+)?(?:/\d+)?)[。.]?', answer_text.strip())
    if not explanation_text.strip() and bare:
        assessment.explanation = Criterion(verdict='missing', feedback='尚未说明解题依据。')
    a, e = assessment.answer.verdict, assessment.explanation.verdict
    if a == 'uncertain' or e == 'uncertain':
        status, outcome = 'needs_review', None
        comment = assessment.answer.feedback + '\n' + assessment.explanation.feedback
        question = '请核对题干和参考答案是否完整；确认后可重试判卷。'
    elif e == 'missing':
        status, outcome = 'awaiting_explanation', None
        comment = ('答案初步正确。' if a == 'correct' else '答案初步与参考不符。') + '还需要说明解题依据，暂不计入答对或答错。'
        question = '请说明你是怎么得到这个答案的，以及用到了什么概念、方法或适用条件。'
    else:
        status, outcome = 'final', a == 'correct' and e == 'valid'
        comment = ('本次判为答对。' if outcome else '本次判为答错。') + '\n' + assessment.answer.feedback + '\n' + assessment.explanation.feedback
        question = ''
    return {'status': status, 'is_correct': outcome, 'assessment': assessment.model_dump(),
            'comment': comment, 'followup_question': question, 'grading_version': GRADE_VERSION,
            'source': 'ai_suggestion'}
