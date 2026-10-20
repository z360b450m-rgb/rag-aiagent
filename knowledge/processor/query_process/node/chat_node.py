"""为普通对话构建提示词，交给后续语言模型节点生成回答。"""

from knowledge.processor.query_process.base import BaseNode
from knowledge.processor.query_process.node.history_compress_node import HistoryCompressNode
from knowledge.processor.query_process.exceptions import StateFieldError
from knowledge.processor.query_process.state import QueryGraphState
from knowledge.prompts.query.query_prompt import CHAT_PROMPT


class ChatNode(BaseNode):
    name = "chat_node"
    history_limit = 6

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """读取当前问题和已有历史，更新 prompt 后返回完整状态。"""
        # 1. 校验当前问题与历史对话。
        #1.1确认或选择后的完整问题已经由前置节点恢复
        query = state.get('rewritten_query') or state.get("original_query")
        if not isinstance(query, str) or not query.strip():
            raise StateFieldError(
                node_name=self.name, field_name="original_query", expected_type=str,
                message="original_query 必须是非空字符串",
            )

        history = state.get("history", [])
        if history is None:
            history = []
        if not isinstance(history, list):
            raise StateFieldError(
                node_name=self.name, field_name="history", expected_type=list,
            )

        # 2. 主流程使用统一预算；独立调用时兼容原来的历史格式。
        history_text = (HistoryCompressNode.format_history(HistoryCompressNode.history_for(state))
                        if state.get('history_compressed') else self._format_history(history))

        # 3. 构建普通对话提示词，由 LLMNode 负责生成回答。
        state["prompt"] = CHAT_PROMPT.format(
            history=history_text or "暂无历史对话",
            question=query.strip(),
        )
        return state

    def _format_history(self, history: list) -> str:
        """按时间顺序展示最近消息；长度不足时优先保留最新消息。"""
        role_labels = {"user": "用户", "assistant": "助手"}
        remaining = max(0, self.config.max_context_chars)
        entries = []

        for message in reversed(history[-self.history_limit:]):
            if remaining <= 0:
                break
            if not isinstance(message, dict):
                continue
            role = message.get("role")
            if not isinstance(role, str) or role not in role_labels:
                continue
            text = message.get("text")
            if text is None:
                text = message.get("content")
            if not isinstance(text, str) or not text.strip():
                continue

            entry = f"{role_labels[role]}：{text.strip()}"
            if len(entry) > remaining:
                entry = entry[:remaining]
            entries.append(entry)
            # 预留消息之间的换行字符。
            remaining -= len(entry) + 1

        return "\n".join(reversed(entries))
