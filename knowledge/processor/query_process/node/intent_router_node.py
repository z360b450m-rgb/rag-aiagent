"""结合当前问题、当前题目和最近对话，选择查询处理路线。"""

import json
import re

from langchain_core.messages import SystemMessage, HumanMessage
from knowledge.processor.query_process.state import QueryGraphState
from knowledge.processor.query_process.base import BaseNode
from knowledge.processor.query_process.exceptions import LLMError, StateFieldError
from knowledge.prompts.query.query_prompt import (
    INTENT_ROUTER_SYSTEM_PROMPT,
    INTENT_ROUTER_USER_TEMPLATE,
)
from knowledge.utils.llm_client_util import get_llm_client


class IntentRouterNode(BaseNode):
    name = "intent_router_node"
    allowed_routes = frozenset({"chat", "rag", "stats"})
    history_limit = 6

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """将分类结果写入状态并返回；具体业务由后续节点处理。"""
        # 1. 检查问题，准备当前题目与最近对话。
        valid_query = self._valid_original_query(state)
        history = state.get("history", [])
        if history is None:
            history = []
        if not isinstance(history, list):
            raise StateFieldError(
                node_name=self.name, field_name="history", expected_type=list,
            )

        context = {
            "query": valid_query,
            "current_question": state.get("current_question"),
            "history": history[-self.history_limit:],
            "selected_knowledge_bases": state.get('kb_ids', []),
        }
        human_prompt = INTENT_ROUTER_USER_TEMPLATE.format(
            context_json=json.dumps(context, ensure_ascii=False, default=str),
        )

        # 2. 调用模型并校验分类结果。
        result = self._intent_router(human_prompt)
        state["route"] = result["route"]
        state["route_reason"] = result["reason"]
        return state

    def _valid_original_query(self, state: QueryGraphState) -> str:
        original_query = state.get("original_query")

        # 先检查类型，避免对 None 或非字符串调用 strip。
        if not isinstance(original_query, str) or not original_query.strip():
            raise StateFieldError(
                node_name=self.name, field_name="original_query", expected_type=str,
                message="original_query 必须是非空字符串",
            )

        return original_query.strip()

    def _intent_router(self, human_prompt: str) -> dict[str, str]:
        try:
            llm = get_llm_client(temperature=0.0, response_format=True)
        except Exception as exc:
            raise LLMError("意图识别模型初始化失败", node_name=self.name, cause=exc) from exc
        if llm is None:
            raise LLMError("意图识别模型不可用", node_name=self.name)

        messages = [
            SystemMessage(content=INTENT_ROUTER_SYSTEM_PROMPT),
            HumanMessage(content=human_prompt),
        ]
        # 输出不合法时重试一次；失败后报错，不猜测处理路线。
        for attempt in range(2):
            try:
                response = llm.invoke(messages)
            except Exception as exc:
                raise LLMError("意图识别模型调用失败", node_name=self.name, cause=exc) from exc

            try:
                return self._parse_result(response.content)
            except (ValueError, TypeError, AttributeError) as exc:
                if attempt == 1:
                    raise LLMError(
                        "意图识别结果不合法，重试后仍无法解析",
                        node_name=self.name, cause=exc,
                    ) from exc
                self.logger.warning("意图识别结果不合法，重新请求一次")
                messages.append(HumanMessage(content=(
                    '请重新分类，只输出包含 route 和 reason 的 JSON 对象。'
                    'route 必须是 chat、rag、stats 之一，reason 必须是非空中文说明。'
                )))

    def _parse_result(self, content: str) -> dict[str, str]:
        """容忍完整的 JSON 代码围栏，但拒绝解释性文字和无效路线。"""
        if not isinstance(content, str) or not content.strip():
            raise ValueError("模型输出必须是非空 JSON 文本")
        text = content.strip()
        fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL)
        if fenced:
            text = fenced.group(1)

        result = json.loads(text)
        if not isinstance(result, dict):
            raise ValueError("分类结果必须是 JSON 对象")
        route = result.get("route")
        reason = result.get("reason")
        if not isinstance(route, str) or route not in self.allowed_routes:
            raise ValueError("route 只能是 chat、rag 或 stats")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("reason 必须是非空字符串")
        return {"route": route, "reason": reason.strip()}
