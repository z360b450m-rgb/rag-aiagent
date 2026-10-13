import json
from typing import Literal

from langchain_core.messages import SystemMessage, HumanMessage
from pydantic import BaseModel, ConfigDict, Field, model_validator

from knowledge.processor.query_process.base import BaseNode
from knowledge.processor.query_process.state import QueryGraphState
from knowledge.prompts.query.request_prompt import REQUEST_PARSE_PROMPT
from knowledge.utils.llm_client_util import get_llm_client


class RequestPlan(BaseModel):
    """
    RequestPlan主要职责：

    1. 定义请求解析结果的字段和取值
    2. 校验操作、对象和错题本名称是否匹配
    """

    model_config = ConfigDict(extra='forbid')
    action: Literal['chat', 'search', 'explain', 'overview', 'statistics', 'list']
    target: Literal['general', 'wrong_entry', 'document']
    notebook_name: str = Field(default='', max_length=255)
    query: str = Field(min_length=1, max_length=2000)
    is_followup: bool = False
    needs_clarification: bool = False
    clarification: str = Field(default='', max_length=500)

    @model_validator(mode='after')
    def valid_request(self):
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
        if self.action in ('statistics', 'list') and self.target != 'wrong_entry':
            raise ValueError('统计和业务列表必须针对个人学习记录')
        #3.2普通对话不能同时指定错题本
        if self.action == 'chat' and (self.target != 'general' or self.notebook_name):
            raise ValueError('普通聊天不能同时指定错题检索对象')
        #3.3指定错题本时，对象必须是个人错题
        if self.notebook_name and self.target != 'wrong_entry':
            raise ValueError('错题本必须对应个人错题')
        #3.4搜索和讲解需要明确的对象，否则先澄清
        if self.action != 'chat' and self.target == 'general' and not self.needs_clarification:
            raise ValueError('检索缺少对象')
        #4.返回校验后的结果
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
        #1.2获取最近6条对话，每条最多600字
        history = [{'role': row.get('role'), 'text': str(row.get('text', ''))[:600]}
                   for row in (state.get('history') or [])[-6:] if isinstance(row, dict)]
        #1.3组装上轮任务范围、当前题目和选中的知识库
        #登录凭证不放入模型上下文
        context = {'history': history,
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
            except (ValueError, TypeError):
                if attempt == 1:
                    #3.3第二次仍无效，构造澄清结果
                    plan = RequestPlan(action='chat', target='general', query=query[:2000],
                        needs_clarification=True, clarification='请明确你要查找或讲解错题、查询统计，还是询问通用知识。')
                else:
                    #3.4第一次无效，补充格式要求后重新解析
                    messages.append(HumanMessage(content='输出格式或字段组合不合法，请按规则重新输出JSON。'))
        #4.更新&返回state
        state['request_plan'] = plan.model_dump()
        state['rewritten_query'] = plan.query
        return state
