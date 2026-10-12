"""根据上游提示词调用语言模型，将完整回答写入查询状态。"""

from knowledge.processor.query_process.base import BaseNode
from knowledge.processor.query_process.exceptions import LLMError, StateFieldError
from knowledge.processor.query_process.state import QueryGraphState
from knowledge.utils.llm_client_util import get_llm_client
from knowledge.utils.sse_util import SSEEvent, push_sse_event


class LLMNode(BaseNode):
    name = "llm_node"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """读取 prompt，生成 answer，返回更新后的完整 state。"""
        # 1. 校验上游准备的提示词。
        prompt = state.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise StateFieldError(
                node_name=self.name, field_name="prompt", expected_type=str,
                message="prompt 必须是非空字符串，请先构建提示词",
            )

        is_stream = state.get("is_stream", False)
        task_id = state.get("task_id", "")
        if is_stream and (not isinstance(task_id, str) or not task_id.strip()):
            raise StateFieldError(
                node_name=self.name, field_name="task_id", expected_type=str,
                message="流式生成需要非空 task_id",
            )

        # 2. 复用模型客户端，优先使用配置中的通用 MODEL。
        try:
            llm_client = get_llm_client(mode_name=self.config.default_model or None)
        except Exception as exc:
            raise LLMError("语言模型初始化失败", node_name=self.name, cause=exc) from exc
        if llm_client is None:
            raise LLMError("语言模型客户端不可用", node_name=self.name)

        # 3. 调用模型；流式模式同时发送 delta，但不发送结束事件。
        try:
            if is_stream:
                answer = self._stream_generate(llm_client, prompt, task_id)
            else:
                response = llm_client.invoke(prompt)
                answer = self._response_text(response)
        except Exception as exc:
            raise LLMError("语言模型生成回答失败", node_name=self.name, cause=exc) from exc

        if not answer.strip():
            raise LLMError("语言模型返回了空回答", node_name=self.name)

        # 4. 沿用项目中更新 state 后返回的写法。
        state["answer"] = answer
        return state

    def _stream_generate(self, llm_client, prompt: str, task_id: str) -> str:
        """逐块推送文本，累积完整回答；异常直接交给上层处理。"""
        parts = []
        for chunk in llm_client.stream(prompt):
            delta = self._response_text(chunk)
            if delta:
                parts.append(delta)
                push_sse_event(task_id, SSEEvent.DELTA, {"delta": delta})
        return "".join(parts)

    @staticmethod
    def _response_text(response) -> str:
        """提取模型文本，兼容流式响应中不含文本的元数据块。"""
        content = response.content
        if content is None:
            return ""
        if not isinstance(content, str):
            raise ValueError("语言模型输出 content 必须是文本")
        return content
