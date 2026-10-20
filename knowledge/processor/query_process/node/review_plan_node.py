"""只读复习分支：校验范围、读取真实记录、带证据的重排序和知识点教学。"""
import json
import os
import re
from datetime import datetime, timedelta, timezone
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

from knowledge.processor.query_process.base import BaseNode
from knowledge.processor.query_process.node.history_compress_node import HistoryCompressNode
from knowledge.processor.query_process.node.request_parse_node import ReviewOptions
from knowledge.processor.query_process.state import QueryGraphState
from knowledge.prompts.query.review_prompt import IMPORTANCE_PROMPT, REVIEW_ANSWER_PROMPT, REVIEW_LEARN_PROMPT
from knowledge.utils.entry_link_util import entry_link
from knowledge.utils.llm_client_util import get_llm_client
from knowledge.utils.review_selection_util import select_review_questions


class RiskEstimate(BaseModel):
    model_config = ConfigDict(extra='forbid')
    probability: float = Field(ge=0, le=1, allow_inf_nan=False)
    source: Literal['das3h', 'beta_binomial']
    model_version: str | None
    fallback_reason: str | None
    evidence_count: StrictInt = Field(ge=0)
    confidence: Literal['no_record','limited','model_estimate']
    validated: bool


class Candidate(BaseModel):
    model_config = ConfigDict(extra='forbid')
    id: str = Field(min_length=1, max_length=64)
    notebook_id: str = Field(min_length=1, max_length=64)
    title: str
    subject: str | None
    tags: list[str]
    question: str
    wrong_answer: str
    correct_answer: str
    material: str
    content_truncated: bool
    has_visual_content: bool
    due_status: Literal['overdue', 'today', 'unscheduled', 'future']
    next_review_date: StrictInt | None = Field(ge=0, le=253402185599000)
    mastery_level: StrictInt = Field(ge=-1, le=4)
    review_count: StrictInt = Field(ge=0)
    wrong_count: StrictInt = Field(ge=0)
    learning_tags: list[str]
    incorrect_count: StrictInt = Field(ge=0)
    judged_count: StrictInt = Field(ge=0)
    recent_incorrect_count: StrictInt = Field(ge=0)
    recent_judged_count: StrictInt = Field(ge=0)
    match_basis: Literal['scope', 'exact_tag', 'text_mention']
    base_score: float = Field(ge=0, le=90, allow_inf_nan=False)
    score_components: dict[str, float]
    risk: RiskEstimate | None = None
    estimated_seconds: StrictInt = Field(default=300,ge=60,le=1800)
    time_estimate_source: Literal['history_median','default'] = 'default'

    @model_validator(mode='after')
    def valid_counts(self):
        if self.review_count < self.judged_count or self.wrong_count != self.incorrect_count:
            raise ValueError('复习次数标签与作答记录不一致')
        if not (self.recent_incorrect_count <= self.incorrect_count <= self.judged_count and
                self.recent_incorrect_count <= self.recent_judged_count <= self.judged_count):
            raise ValueError('复习计数不一致')
        components = self.score_components
        maxima = {'urgency': 30, 'repeated_errors': 25, 'recent_error_rate': 15, 'mastery': 20}
        if set(components) != set(maxima) or any(not 0 <= components[key] <= cap for key, cap in maxima.items()):
            raise ValueError('优先级分项无效')
        if abs(sum(components.values()) - self.base_score) > 0.001:
            raise ValueError('优先级分数不一致')
        expected = {'urgency': {'overdue':30, 'today':20, 'unscheduled':10, 'future':0}[self.due_status],
            'repeated_errors': min(self.incorrect_count, 5) * 5,
            'recent_error_rate': (15 * self.recent_incorrect_count / self.recent_judged_count
                                  if self.recent_judged_count else 0),
            'mastery': 12 if self.mastery_level == -1 else 20 - 5 * self.mastery_level}
        if any(abs(components[key] - value) > 0.001 for key, value in expected.items()):
            raise ValueError('优先级与学习记录不一致')
        if self.risk is None:
            self.risk = RiskEstimate(probability=(self.incorrect_count+1)/(self.judged_count+2),
                source='beta_binomial',model_version=None,fallback_reason='legacy_backend',
                evidence_count=self.judged_count,confidence='no_record' if not self.judged_count else 'limited',validated=False)
        if self.risk.evidence_count != self.judged_count:
            raise ValueError('风险依据次数与作答记录不一致')
        if self.risk.source == 'beta_binomial':
            if self.risk.validated or abs(self.risk.probability-(self.incorrect_count+1)/(self.judged_count+2)) > 1e-9:
                raise ValueError('回退风险与真实计数不一致')
        elif not self.risk.validated or not self.risk.model_version or self.risk.fallback_reason:
            raise ValueError('训练模型风险缺少有效模型标识')
        if (self.risk.confidence == 'no_record') != (self.judged_count == 0):
            raise ValueError('风险证据状态不一致')
        return self


class CandidateResult(BaseModel):
    model_config = ConfigDict(extra='forbid')
    source: Literal['mysql']
    timezone: Literal['Asia/Shanghai']
    as_of: str
    filters: dict
    total_count: StrictInt = Field(ge=0)
    candidate_limit: StrictInt = Field(ge=1, le=50)
    truncated: bool
    items: list[Candidate] = Field(max_length=50)
    ranking_version: Literal['review-v1','review-v2']
    definitions: dict[str, str]

    @model_validator(mode='after')
    def valid_items(self):
        ids = [row.id for row in self.items]
        if len(ids) != len(set(ids)) or len(ids) > self.candidate_limit or self.total_count < len(ids):
            raise ValueError('复习候选数量或ID无效')
        if self.truncated != (self.total_count > len(ids)):
            raise ValueError('候选截断标记不一致')
        return self


class ImportanceItem(BaseModel):
    model_config = ConfigDict(extra='forbid')
    index: StrictInt = Field(ge=1, le=50)
    importance: Literal['unknown', 'ordinary', 'foundational', 'integrative']
    evidence: list[str] = Field(default_factory=list, max_length=2)
    reason: str = Field(max_length=200)


class ImportanceResult(BaseModel):
    model_config = ConfigDict(extra='forbid')
    items: list[ImportanceItem] = Field(max_length=50)


def compact_rows(rows, budget):
    """保留题目关联/计数，按题均分正文预算；截断显式标注。"""
    result = []
    per_text = max(80, min(1800, budget // max(1, len(rows)) // 5))
    for row in rows:
        item = dict(row)
        for key in ('question', 'wrong_answer', 'correct_answer', 'material'):
            if len(item[key]) > per_text:
                item['content_truncated'] = True
            item[key] = item[key][:per_text]
        result.append(item)
    return result


class ReviewPlanNode(BaseNode):
    name = 'review_plan_node'

    def process(self, state: QueryGraphState) -> QueryGraphState:
        token = state.get('stats_access_token', '')
        state['stats_access_token'] = ''
        if not state.get('user_id') or not token.startswith('Bearer '):
            state['answer'] = '读取个人复习题目需要登录，请在错题系统登录后重试。'
            return state
        plan = state['request_plan']
        previous = state.get('active_context') or {}
        scope = state.get('task_context') or {}
        continuing = (plan.get('is_followup') and previous.get('task_type') == 'review' and
            previous.get('notebook_ids', []) == scope.get('notebook_ids', []) and
            previous.get('kb_ids', []) == scope.get('kb_ids', []))
        options = dict(previous.get('review_options') or {}) if continuing else {}
        changes = ReviewOptions.model_validate(plan.get('review') or {}).model_dump(exclude_none=True)
        options.update({key: value.strip() if isinstance(value, str) else value for key, value in changes.items()
                        if key != 'question_number'})
        options.setdefault('scope', 'due')
        options.setdefault('knowledge_point', '')
        options.setdefault('subject', '')
        options.setdefault('limit', 5)
        if plan['action'] == 'learn' and 'scope' not in changes:
            options['scope'] = 'all'
        ids = []
        number = changes.get('question_number')
        if number is not None:
            saved = previous.get('review_entry_ids') or []
            if not continuing or number > len(saved):
                state['answer'] = '这个序号没有对应当前范围的复习题，请先获取复习列表或指定知识点。'
                return state
            ids = [saved[number - 1]]
        elif continuing and plan['action'] == 'learn' and not any(
                key in changes for key in ('knowledge_point', 'subject')):
            ids = previous.get('review_focus_ids') or previous.get('review_entry_ids') or []
        if state.get('entry_request'):
            ids = [state['entry_request']['entry_id']]
            options.update(scope='all', limit=1, knowledge_point='', subject='')
            options.pop('minutes', None)
        if plan['action'] == 'learn' and ids:
            #已选题的知识点教学不受模型继承的到期筛选影响。
            options['scope'] = 'all'
        request = {'notebook_ids': state.get('notebook_ids') or [], 'entry_ids': ids,
            'knowledge_point': options['knowledge_point'], 'subject': options['subject'],
            'scope': options['scope'], 'limit': 30}
        base_url = os.getenv('NOTES_API_URL', 'http://127.0.0.1:8000').rstrip('/')
        try:
            with httpx.Client(timeout=30, trust_env=False) as client:
                response = client.post(f'{base_url}/api/review-agent/review-candidates', json=request,
                    headers={'Authorization': token})
            if response.status_code in (401, 403):
                state['answer'] = '登录已过期或无效，请重新登录后安排复习。'
                return state
            response.raise_for_status()
            data = CandidateResult.model_validate(response.json()).model_dump()
            if data['filters'] != request:
                raise ValueError('返回范围与请求不一致')
            if request['notebook_ids'] and any(row['notebook_id'] not in request['notebook_ids'] for row in data['items']):
                raise ValueError('返回错题本超出范围')
            if ids and any(row['id'] not in ids for row in data['items']):
                raise ValueError('返回题目超出范围')
            if state.get('entry_request') and [row['id'] for row in data['items']] != ids:
                raise ValueError('指定题目已不可用')
            if options['scope'] == 'due' and any(row['due_status'] == 'future' for row in data['items']):
                raise ValueError('待复习范围包含未来题目')
            if options['knowledge_point'] and any(row['match_basis'] == 'scope' for row in data['items']):
                raise ValueError('知识点筛选没有匹配依据')
            point = options['knowledge_point']
            for row in data['items']:
                if options['subject'] and row['subject'] != options['subject']:
                    raise ValueError('返回学科超出范围')
                if point and ((row['match_basis'] == 'exact_tag' and point not in row['tags']) or
                              (row['match_basis'] == 'text_mention' and point not in row['title'] and point not in row['question'])):
                    raise ValueError('知识点匹配依据不成立')
        except (httpx.HTTPError, ValueError, TypeError):
            state['answer'] = '暂时无法取得可靠的复习题目。请确认错题后端已更新并正常运行，或重新获取复习列表。'
            return state
        if not data['items']:
            state['answer'] = ('当前范围没有匹配的待复习题。可以指定知识点主动练习，或查看其他错题本。'
                if options['scope'] == 'due' else '没有找到匹配的题目。请核对知识点标签、学科或错题本范围。')
            return state
        rows = data['items']
        if state.get('entry_request'):
            scope = {**scope, 'notebook_ids': [rows[0]['notebook_id']]}
            state['notebook_ids'] = scope['notebook_ids']
        if plan['action'] == 'learn':
            #教学追问保持原显示顺序，不随最新风险重排而更换所指的题。
            if ids:
                order = {value: index for index, value in enumerate(ids)}
                rows.sort(key=lambda row: order[row['id']])
            data['importance_status'] = 'not_requested_for_lesson'
        else:
            rows, data['importance_status'] = self._rerank(rows)
        if plan['action'] == 'learn':
            selected = rows[:1 if number is not None else options['limit']]
            data['selection'] = {'method':'lesson_reference','estimated_seconds':None,'budget_seconds':None}
        else:
            selected,data['selection'] = select_review_questions(rows,1 if number is not None else options['limit'],options.get('minutes'))
        if not selected:
            state['answer'] = '当前时间预算不足以安排一整道复习题，请增加时间，或先学习某道题的知识点。'
            return state
        saved_order = previous.get('review_entry_ids') or []
        for index, row in enumerate(selected, 1):
            row['url'] = entry_link(row['notebook_id'], row['id'])
            row['display_number'] = (saved_order.index(row['id']) + 1
                if continuing and plan['action'] == 'learn' and row['id'] in saved_order else index)
        data.update(items=compact_rows(selected, self.config.max_context_chars),
            ranking_pool_count=len(rows), selected_count=len(selected), review_options=options,
            estimated_minutes=True)
        state['review_result'] = data
        state['task_context'] = {**scope, 'task_type': 'review', 'review_options': options,
            'review_entry_ids': (saved_order if continuing and plan['action'] == 'learn' and ids else
                                 [row['id'] for row in selected]),
            'review_focus_ids': [row['id'] for row in selected] if plan['action'] == 'learn' else [],
            'current_question': {'id': selected[0]['id']} if len(selected) == 1 else None}
        template = REVIEW_LEARN_PROMPT if plan['action'] == 'learn' else REVIEW_ANSWER_PROMPT
        entry_request = state.get('entry_request')
        hint_only = ((not entry_request or entry_request['action'] == 'discuss_question') and plan['action'] == 'learn' and
            bool(re.search(r'只.*提示|先.*提示|不要.*答案|别.*答案', state['original_query'])))
        state['prompt'] = template.format(question=state.get('rewritten_query') or state['original_query'],
            history=self._lesson_history(HistoryCompressNode.history_for(state), entry_request,
                                         prepared=state.get('history_compressed', False)),
            result=json.dumps(self._answer_data(data, hint_only), ensure_ascii=False))
        return state

    @staticmethod
    def _lesson_history(history, entry_request, *, prepared=False):
        # 只带教学对话文字，预算优先留给最近回复，避免长题目快照挤掉引导问题。
        # 显式选题时按助手保存的真实题目范围筛选，不能继承其他题的作答。
        if entry_request:
            selected, pending_user = [], []
            for row in history:
                if row.get('role') == 'user':
                    if prepared and pending_user and row.get('_id') and row.get('_id') == pending_user[-1].get('_id'):
                        pending_user.append(row)
                    else:
                        pending_user = [row]
                elif row.get('role') == 'assistant':
                    context = row.get('task_context') or {}
                    focus = context.get('review_focus_ids') or context.get('review_entry_ids') or []
                    if focus == [entry_request['entry_id']]:
                        if pending_user:
                            selected.extend(pending_user)
                        selected.append(row)
                    pending_user = []
            history = selected
        if prepared:
            # 显式选题时上面的归属筛选仍有效，全局摘要不作为某一道题的作答证据。
            return json.dumps([{'role': row['role'], 'text': row.get('text', '')}
                               for row in history if row.get('role') in ('system', 'user', 'assistant')],
                              ensure_ascii=False)
        messages, remaining = [], 6000
        for row in reversed(history[-6:]):
            if row.get('role') not in ('user', 'assistant') or not isinstance(row.get('text'), str):
                continue
            budget = min(2000, remaining)
            text = row['text']
            if len(text) > budget:
                # 引导问题常在回复末尾，截取首尾而非仅保留开头。
                marker = '\n[中间内容省略]\n'
                if budget > len(marker) + 2:
                    head = (budget - len(marker)) // 2
                    tail = budget - len(marker) - head
                    text = text[:head] + marker + text[-tail:]
                else:
                    text = text[-budget:] if budget else ''
            if not text:
                continue
            messages.append({'role': row['role'], 'text': text})
            remaining -= len(text)
            if remaining == 0:
                break
        return json.dumps(list(reversed(messages)), ensure_ascii=False)

    @staticmethod
    def _answer_data(data, hint_only=False):
        """将内部字段转为面向教学的事实，日期由程序转换，避免模型换算时间戳。"""
        items = []
        for row in data['items']:
            recent_total = row['recent_judged_count']
            timestamp = row['next_review_date']
            item = {'序号': row['display_number'], '标题': row['title'], '原题链接': row['url'],
                '学科': row['subject'], '已标注知识点': row['tags'], '题干': row['question'],
                '公共材料': row['material'], '已提供的错误答案': row['wrong_answer'],
                '正文已截断': row['content_truncated'], '包含未提供的图形': row['has_visual_content'],
                '复习状态': {'overdue':'逾期', 'today':'安排在今天', 'unscheduled':'尚未安排', 'future':'尚未到期'}[row['due_status']],
                '下次复习时间': datetime.fromtimestamp(timestamp / 1000, timezone(timedelta(hours=8))).isoformat() if timestamp is not None else None,
                '复习次数': row['review_count'], '累计已记录复习答错次数': row['incorrect_count'],
                '近30天已判断对错的作答次数': recent_total,
                '近30天错误率百分比': round(100 * row['recent_incorrect_count'] / recent_total, 2) if recent_total else None,
                '掌握状态': {-1:'未复习',0:'系统记录未掌握',1:'一次复习',2:'二次复习',3:'三次复习',4:'系统记录已掌握'}[row['mastery_level']],
                '知识点匹配依据': {'scope':'当前范围', 'exact_tag':'已有标签精确匹配', 'text_mention':'仅题干或标题字面提及，需核对实际考查内容'}[row['match_basis']]}
            risk = row['risk']
            item['风险估计来源'] = '已通过离线评估的训练模型' if risk['source'] == 'das3h' else '基于明确作答次数的平滑回退'
            item['风险模型版本'] = risk['model_version']
            item['风险作答证据量'] = risk['evidence_count']
            item['风险预测百分比'] = round(risk['probability']*100,2) if risk['evidence_count'] else None
            item['风险说明'] = ('没有该题作答证据，排序数值来自先验或知识点模型，不能当作实际错误率'
                if not risk['evidence_count'] else '模型估计，不是实际错误率；重要性不参与风险概率计算')
            item['建议用时秒数'] = row['estimated_seconds']
            item['用时估计依据'] = '历史有效用时中位数' if row['time_estimate_source'] == 'history_median' else '默认估计'
            if not hint_only:
                item['已提供的正确答案'] = row['correct_answer']
            assessment = row.get('importance_assessment')
            if assessment:
                item['教学重要性建议'] = {'unknown':'证据不足，未知', 'ordinary':'普通单项练习',
                    'foundational':'基础关键方法', 'integrative':'多个方法综合应用'}[assessment['importance']]
                item['重要性建议依据'] = assessment['reason']
                item['重要性依据引文'] = assessment['evidence']
                item['综合优先分'] = row['priority_score']
            items.append(item)
        return {'数据时间':data['as_of'], '时区':'Asia/Shanghai', '当前筛选条件':data['review_options'],
            '匹配题目总数':data['total_count'], '参与排序的候选数量':data['ranking_pool_count'],
            '候选集已截断':data['truncated'], '本次题目数量':data['selected_count'],
            '预算选题结果':data['selection'],
            '仅给提示':hint_only, '重要性评估状态':data['importance_status'], '题目':items}

    def _rerank(self, rows):
        summaries = compact_rows(rows, self.config.max_context_chars)
        summaries = [{'index': index, **{key: row[key] for key in (
            'question', 'correct_answer', 'material', 'tags', 'content_truncated', 'has_visual_content')}}
            for index, row in enumerate(summaries, 1)]
        assessments = {}
        status = 'unavailable'
        try:
            response = get_llm_client(temperature=0.0, response_format=True,
                timeout_seconds=20, max_retries=0).invoke(
                IMPORTANCE_PROMPT.format(candidates=json.dumps(summaries, ensure_ascii=False)))
            result = ImportanceResult.model_validate_json(response.content)
            indexes = [item.index for item in result.items]
            if len(indexes) != len(set(indexes)) or set(indexes) != set(range(1, len(rows) + 1)):
                raise ValueError('重要性评估题目关联不完整')
            for item in result.items:
                summary = summaries[item.index - 1]
                texts = [summary[key] for key in ('question', 'correct_answer', 'material')]
                grounded = bool(item.evidence) and all(
                    quote.strip() and len(quote) <= 120 and any(quote in value for value in texts)
                    for quote in item.evidence)
                if item.evidence and not grounded:
                    continue
                if item.importance != 'unknown' and (not grounded or not summary['question'].strip() or
                        summary['content_truncated'] or summary['has_visual_content']):
                    continue
                assessments[item.index] = item.model_dump(exclude={'index'})
                if item.importance == 'unknown':
                    assessments[item.index]['evidence'] = []
            status = 'complete' if len(assessments) == len(rows) else 'partial'
        except Exception:
            #重要性服务失效不丢失真实复习记录，也不猜测重要性。
            self.logger.warning('教学重要性评估未完成，保留真实记录优先级')
        for index, row in enumerate(rows, 1):
            assessment = assessments.get(index, {'importance': 'unknown', 'evidence': [], 'reason': '没有通过校验的教学重要性依据'})
            weight = {'unknown':1.0,'ordinary':1.0,'foundational':1.25,'integrative':1.5}[assessment['importance']]
            row.update(importance_assessment=assessment, importance_weight=weight,
                priority_score=row['risk']['probability']*weight)
        #同分保持后端的到期时间顺序，避免重排序丢失逾期先后。
        rows.sort(key=lambda row: -row['priority_score'])
        return rows, status
