"""提取白名单筛选条件，通过业务后端查询当前账号的MySQL统计。"""

import json
import os
from datetime import date, datetime, timedelta, timezone
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, model_validator

from knowledge.processor.query_process.base import BaseNode
from knowledge.processor.query_process.node.history_compress_node import HistoryCompressNode
from knowledge.processor.query_process.state import QueryGraphState
from knowledge.prompts.query.stats_prompt import STATS_PLAN_PROMPT, STATS_ANSWER_PROMPT
from knowledge.utils.llm_client_util import get_llm_client


class StatsPlan(BaseModel):
    model_config = ConfigDict(extra='forbid')
    kind: Literal['overview', 'entries', 'reviews'] = 'overview'
    subject: str = Field(default='', max_length=100)
    tag: str = Field(default='', max_length=100)
    notebook: str = Field(default='', max_length=255)
    keyword: str = Field(default='', max_length=100)
    date_from: date | None = None
    date_to: date | None = None
    limit: int = Field(default=20, ge=1, le=50)
    compare_previous: bool = False
    clarification: str = Field(default='', max_length=500)

    @model_validator(mode='after')
    def valid_dates(self):
        if self.date_from and self.date_to and self.date_from >= self.date_to:
            raise ValueError('日期范围不合法')
        if self.compare_previous and (not self.date_from or not self.date_to):
            raise ValueError('比较需要完整日期范围')
        return self


class StatsNode(BaseNode):
    """
    StatsNode主要职责：

    1. 获取登录凭证，提取和校验统计筛选条件
    2. 调用错题业务后端，查询当前用户的MySQL记录
    3. 组装统计回答提示词，更新state并返回给语言模型节点
    """

    name = 'stats_node'

    def process(self, state: QueryGraphState) -> QueryGraphState:
        #1.获取&校验登录凭证
        #凭证只用于调用业务后端，不进入提示词和历史记录
        token = state.get('stats_access_token', '')
        state['stats_access_token'] = ''
        if not token.startswith('Bearer '):
            state['answer'] = '查询个人学习统计需要登录，请在错题系统登录后重试。'
            return state

        #2.提取&校验统计筛选条件
        #2.1组装当前时间、历史和问题
        prompt = STATS_PLAN_PROMPT.format(
            now=datetime.now(timezone(timedelta(hours=8))).isoformat(),
            history=json.dumps(HistoryCompressNode.prompt_history(state), ensure_ascii=False),
            question=state.get('rewritten_query') or state['original_query'],
        )
        #2.2调用模型提取条件，模型不生成SQL
        response = get_llm_client(temperature=0.0, response_format=True).invoke(prompt)
        #2.3校验允许的统计字段和日期范围
        try:
            plan = StatsPlan.model_validate_json(response.content)
        except (ValueError, TypeError):
            state['answer'] = '暂时无法确定统计条件，请明确学科、日期范围，以及需要数量还是记录列表。'
            return state
        if plan.clarification:
            state['answer'] = plan.clarification
            return state

        #3.调用业务后端&获取统计结果
        #请求地址来自配置，用户身份由业务后端验证
        base_url = os.getenv('NOTES_API_URL', 'http://127.0.0.1:8000').rstrip('/')
        try:
            with httpx.Client(timeout=30, trust_env=False) as client:
                result = client.post(f'{base_url}/api/review-agent/stats',
                                     json=plan.model_dump(mode='json', exclude={'clarification'}),
                                     headers={'Authorization': token})
            #3.1校验登录状态
            if result.status_code in (401, 403):
                state['answer'] = '登录已过期或无效，请在错题系统重新登录后查询统计。'
                return state
            result.raise_for_status()
            #3.2获取&校验MySQL统计结果
            data = result.json()
            if not isinstance(data, dict) or data.get('source') != 'mysql' or 'entry_count' not in data:
                raise ValueError('统计结果格式错误')
        except (httpx.HTTPError, ValueError):
            state['answer'] = '暂时无法读取学习统计，请确认错题后端和MySQL正常运行后重试。'
            return state

        #4.组装回答提示词&更新state
        state['stats_result'] = data
        state['prompt'] = STATS_ANSWER_PROMPT.format(
            question=state.get('rewritten_query') or state['original_query'], result=json.dumps(data, ensure_ascii=False),
        )
        #5.返回state，交给语言模型节点流式输出
        return state
