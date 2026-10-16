import json
import re
from typing import Literal

from langchain_core.messages import SystemMessage, HumanMessage
from pydantic import BaseModel, ConfigDict, Field, model_validator

from knowledge.processor.query_process.base import BaseNode
from knowledge.processor.query_process.state import QueryGraphState
from knowledge.prompts.query.request_prompt import REQUEST_PARSE_PROMPT
from knowledge.utils.llm_client_util import get_llm_client
from knowledge.utils.clarification_util import resume_pending_request
from knowledge.utils.notebook_scope_util import load_notebook_catalog
from knowledge.schema.wrong_entry_semantic import RetrievalIntent


class ReviewOptions(BaseModel):
    """仅允许用户表达的条件；None表示未指定，追问时可继承。"""
    model_config = ConfigDict(extra='forbid')
    knowledge_point: str | None = Field(default=None, max_length=100)
    subject: str | None = Field(default=None, max_length=100)
    scope: Literal['due', 'all'] | None = None
    limit: int | None = Field(default=None, ge=1, le=20)
    minutes: int | None = Field(default=None, ge=1, le=180)
    question_number: int | None = Field(default=None, ge=1, le=20)


class ClarificationOption(BaseModel):
    """可执行回答只包含操作和名称，业务ID由范围节点校验。"""

    model_config = ConfigDict(extra='forbid')
    label: str = Field(min_length=1, max_length=80)
    action: Literal['chat', 'search', 'explain', 'overview', 'statistics', 'list', 'review_plan', 'learn']
    target: Literal['general', 'wrong_entry', 'document']
    notebook_name: str = Field(default='', max_length=255)
    query: str = Field(min_length=1, max_length=2000)
    review: ReviewOptions = Field(default_factory=ReviewOptions)


class RequestPlan(BaseModel):
    """
    RequestPlan主要职责：

    1. 定义请求解析结果的字段和取值
    2. 校验操作、对象和错题本名称是否匹配
    """

    model_config = ConfigDict(extra='forbid')
    retrieval_intent: RetrievalIntent | None = None
    action: Literal['chat', 'search', 'explain', 'overview', 'statistics', 'list', 'review_plan', 'learn']
    target: Literal['general', 'wrong_entry', 'document']
    notebook_name: str = Field(default='', max_length=255)
    query: str = Field(min_length=1, max_length=2000)
    is_followup: bool = False
    needs_clarification: bool = False
    clarification: str = Field(default='', max_length=500)
    clarification_kind: Literal['confirm', 'choose'] = 'choose'
    clarification_options: list[ClarificationOption] = Field(default_factory=list, max_length=3)
    review: ReviewOptions = Field(default_factory=ReviewOptions)

    @model_validator(mode='after')
    def valid_request(self):
        if self.retrieval_intent is not None and (self.target != 'wrong_entry' or self.action not in ('search', 'explain', 'overview')):
            raise ValueError('题目关系检索用途只能用于个人错题内容检索')
        #1.清洗当前问题和错题本名称
        self.query = self.query.strip()
        self.notebook_name = self.notebook_name.strip()

        #2.校验当前问题和澄清内容
        if not self.query:
            raise ValueError('问题不能为空')
        if self.needs_clarification and not self.clarification.strip():
            raise ValueError('澄清问题不能为空')

        #3.校验操作和对象的组合
        #3.1统计和列表只能查询个人学习记录
        if self.action in ('statistics', 'list', 'review_plan') and self.target != 'wrong_entry':
            raise ValueError('统计和业务列表必须针对个人学习记录')
        if self.action == 'learn' and self.target not in ('wrong_entry', 'document'):
            raise ValueError('知识点学习必须针对错题或教学资料')
        if self.target == 'document' and (self.review.question_number is not None or self.review.scope == 'due'):
            raise ValueError('资料学习不能使用错题序号或到期条件')
        if self.action not in ('review_plan', 'learn') and any(
                value is not None for value in self.review.model_dump().values()):
            raise ValueError('复习条件只能用于复习计划或错题知识点学习')
        if self.review.question_number is not None and not self.is_followup:
            raise ValueError('题目序号必须对应上轮已确认的复习列表')
        #3.2普通对话不能同时指定错题本
        if self.action == 'chat' and (self.target != 'general' or self.notebook_name):
            raise ValueError('普通聊天不能同时指定错题检索对象')
        #3.3指定错题本时，对象必须是个人错题
        if self.notebook_name and self.target != 'wrong_entry':
            raise ValueError('错题本必须对应个人错题')
        #3.4搜索和讲解需要明确的对象，否则先澄清
        if self.action != 'chat' and self.target == 'general' and not self.needs_clarification:
            raise ValueError('检索缺少对象')
        #4.可执行选项必须独立满足请求规则，不能携带模型生成的ID
        for option in self.clarification_options:
            if not option.label.strip():
                raise ValueError('选项文字不能为空')
            RequestPlan.model_validate({**option.model_dump(exclude={'label'}),
                                        'is_followup': self.is_followup})
        if self.needs_clarification and self.clarification_kind == 'confirm' and len(self.clarification_options) != 1:
            raise ValueError('确认问题必须对应一个明确操作')
        #5.返回校验后的结果
        return self


class RequestParseNode(BaseNode):
    """
    RequestParseNode主要职责：

    1. 获取当前问题、最近对话和上轮任务范围
    2. 调用语言模型，提取操作、对象和完整查询
    3. 校验解析结果，更新state并返回给范围解析节点
    """

    name = 'request_parse_node'

    def process(self, state: QueryGraphState) -> QueryGraphState:
        #1.获取&校验输入参数
        #1.1获取当前问题
        query = state.get('original_query')
        if not isinstance(query, str) or not query.strip():
            raise ValueError('当前问题不能为空')
        if state.get('entry_request'):
            from knowledge.schema.query_schema import EntryRequest
            selected = EntryRequest.model_validate(state['entry_request'])
            instruction = (query.strip() if selected.action == 'discuss_question' else
                '讲解当前题目的知识点、关键方法和常见误区，最后给一道明确标为示例的自测题。'
                if selected.action == 'learn_knowledge' else
                '为当前题目建议一次复习安排，按独立作答、核对关键步骤、复述方法组织，说明预计用时。')
            plan = RequestPlan(action='review_plan' if selected.action == 'arrange_review' else 'learn',
                target='wrong_entry', query=instruction, is_followup=selected.action == 'discuss_question',
                review=ReviewOptions(scope='all', limit=1))
            state.update(request_plan=plan.model_dump(), rewritten_query=plan.query,
                         pending_request={}, clarification_choices=[], pending_handled=False)
            return state
        #1.2短回复优先恢复服务端保存的任务，不重新猜测用户意图
        if resume_pending_request(state):
            state['request_plan'] = RequestPlan.model_validate(state['request_plan']).model_dump()
            return state
        pending = state.get('pending_request') or {}
        state['pending_request'] = {}
        state['clarification_choices'] = []
        #1.3获取最近6条对话，每条最多600字
        history = [{'role': row.get('role'), 'text': str(row.get('text', ''))[:600]}
                   for row in (state.get('history') or [])[-6:] if isinstance(row, dict)]
        #1.4选中知识库时读取实际错题本范围，避免把错题本误认为教学资料
        selected_books = []
        document_names = []
        if state.get('kb_ids') and state.get('user_id'):
            from knowledge.services.document_library_service import list_libraries
            document_names = [row['name'] for row in list_libraries(state['user_id'], state['kb_ids'], ready_only=True)]
        if (state.get('kb_ids') and state.get('user_id') and state.get('stats_access_token')
                and not document_names):
            try:
                catalog = load_notebook_catalog(state['stats_access_token'])
                state['scope_catalog'] = catalog
                book_ids = {row['notebook_id'] for row in catalog['indexes']
                            if row['kb_id'] in state['kb_ids'] and row['indexed_count'] > 0}
                selected_books = [row['name'] for row in catalog['items'] if row['id'] in book_ids]
            except Exception:
                #读取失败不编造对象，后续范围节点继续校验
                pass
        #1.5组装上轮任务范围、当前题目和选中的知识库
        #登录凭证不放入模型上下文
        context = {'history': history,
                   'pending_request': pending,
                   'selected_resource_notebooks': selected_books,
                   'selected_document_names': document_names,
                   'active_context': state.get('active_context') or {},
                   'current_question': state.get('current_question'),
                   'selected_knowledge_bases': state.get('kb_ids') or []}
        #2.组装提示词&获取语言模型
        #本轮问题放在最后，优先于历史中的旧任务
        messages = [SystemMessage(content=REQUEST_PARSE_PROMPT),
                    HumanMessage(content='以下为背景数据：' + json.dumps(context, ensure_ascii=False, default=str)),
                    HumanMessage(content='以下为本轮用户原话，优先于背景和旧任务：\n' + query)]
        model = get_llm_client(temperature=0.0, response_format=True)
        #3.调用模型&校验解析结果
        #最多执行2次，结果一直无效时返回澄清问题
        for attempt in range(2):
            #3.1获取模型输出
            response = model.invoke(messages)
            try:
                #3.2校验JSON字段和操作组合
                plan = RequestPlan.model_validate_json(response.content)
                break
            except (ValueError, TypeError) as error:
                if attempt == 1:
                    #3.3第二次仍无效，构造澄清结果
                    plan = RequestPlan(action='chat', target='general', query=query[:2000],
                        needs_clarification=True, clarification='请明确你要学习知识库内容、安排复习、学习错题知识点、查找错题、查询统计，还是询问通用知识。')
                else:
                    #3.4第一次无效，补充格式要求后重新解析
                    messages.append(HumanMessage(content=f'输出格式或字段组合不合法：{str(error)[:600]}。请按规则重新输出JSON。'))
        #4.多题上下文中的单题指代必须由程序校验，不能依赖模型猜测。
        previous = state.get('active_context') or {}
        saved_ids = previous.get('review_entry_ids') or []
        focused = previous.get('review_focus_ids') or []
        explicit_number = (re.search(r'第\s*(?:\d+|[一二三四五六七八九十两]+)\s*(?:道|题|个)|(?:\d+|[一二三四五六七八九十两]+)\s*号题', query) or
                           re.fullmatch(r'\s*(?:\d{1,2}|[一二三四五六七八九十两]+)[。.!！]?\s*', query))
        if plan.review.question_number is not None and not explicit_number:
            #模型不得为“这道题”等没有实际序号的原话补出第一道。
            plan.review.question_number = None
        singular_reference = re.search(r'(?:这|那|该)(?:一)?(?:道|个)?(?:错)?题|它(?!们)', query)
        if (plan.action == 'learn' and plan.target == 'wrong_entry' and previous.get('task_type') == 'review' and
                len(saved_ids) > 1 and len(focused) != 1 and not previous.get('current_question') and
                not explicit_number and
                (not plan.review.knowledge_point or plan.review.knowledge_point not in query) and singular_reference):
            options = [ClarificationOption(label=f'讲解第{index}道题', action='learn', target='wrong_entry',
                notebook_name=previous.get('notebook_name', ''), query=f'讲解上轮复习列表中第{index}道题的知识点',
                review=ReviewOptions(question_number=index)) for index in range(1, min(len(saved_ids), 3) + 1)]
            plan = RequestPlan.model_validate({**plan.model_dump(), 'is_followup': True,
                'needs_clarification': True, 'clarification_kind': 'choose',
                'clarification': '上轮有多道复习题，你指哪一道？请选择或回复具体题目序号。',
                'clarification_options': [option.model_dump() for option in options]})
        #5.更新&返回state
        state['request_plan'] = plan.model_dump()
        state['rewritten_query'] = plan.query
        return state
