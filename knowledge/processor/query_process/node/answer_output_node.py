"""答案生成、流式输出和对话历史写入。"""

import json
from typing import List, Dict, Any, Tuple
from knowledge.processor.query_process.base import BaseNode
from knowledge.processor.query_process.node.history_compress_node import HistoryCompressNode
from knowledge.processor.query_process.state import QueryGraphState
from knowledge.prompts.query.query_prompt import ANSWER_PROMPT
from knowledge.prompts.query.knowledge_learn_prompt import KNOWLEDGE_LEARN_PROMPT
from knowledge.utils.llm_client_util import get_llm_client
from knowledge.utils.task_util import set_task_result
from knowledge.utils.sse_util import push_sse_event, SSEEvent
from knowledge.utils.mongo_history_util import save_chat_message
from knowledge.utils.entry_link_util import entry_link


class AnswerOutputNode(BaseNode):
    name = "answer_output_node"

    def process(self, state: QueryGraphState) -> QueryGraphState:

        task_id = state.get("task_id")
        is_stream = state.get("is_stream")

        # 1. 已有答案 → 直接返回
        if state.get("answer"):
            self._push_existing_answer(state)

        # 2. 构建提示词 → 调用 LLM 生成答案
        else:
            prompt = self._build_prompt(state)
            state["prompt"] = prompt
            self._generate_answer(state, prompt)

        # 3. 写入历史记录（用户问题 + 助手回答）
        self._write_history(state)
        #3.1回答选项与最终答案一起输出，操作计划仅保存到服务端历史
        choices = state.get('clarification_choices') or []
        if not is_stream:
            set_task_result(task_id, 'clarification_choices', choices)

        # 4. 流式模式发送结束事件
        if is_stream:
            push_sse_event(task_id, SSEEvent.FINAL,
                           {"answer": state.get("answer", ""), 'clarification_choices': choices})
        return state

    def _push_existing_answer(self, state: QueryGraphState):
        """非流式模式：存入任务结果；流式模式：让 FINAL 统一推送。"""
        if not state.get("is_stream"):
            set_task_result(state["task_id"], "answer", state["answer"])

    def _generate_answer(self, state, prompt):
        self.log_step("generate", "生成答案")
        task_id = state["task_id"]

        if state.get("is_stream"):
            llm_client = get_llm_client()
            if llm_client is None:
                raise ValueError("LLM 客户端初始化失败")
            state["answer"] = self._stream_generate(llm_client, prompt, task_id)
        else:
            state["answer"] = self._invoke_generate(prompt)
            set_task_result(task_id, "answer", state["answer"])

    def _build_prompt(self, state: QueryGraphState) -> str:
        char_budget = self.config.max_context_chars
        # 为统一历史先留位置，避免检索资料耗尽预算后摘要被整体丢弃。
        if state.get('history_compressed'):
            history_str = HistoryCompressNode.format_history(HistoryCompressNode.history_for(state))
            char_budget = max(0, char_budget - len(history_str))

        # 1. 获取问题和商品名
        question = state.get("rewritten_query") or state.get("original_query", "")
        item_names = [state.get('knowledge_library_names', {}).get(name, name) for name in state['item_names']]

        # 2. 格式化上下文文档
        context_str, char_budget = self._format_reranked_docs(
            state.get("reranked_docs") or [], char_budget
        )
        if state.get('semantic_retrieval'):
            rules = ('以下关系状态由检索程序提供。candidate/uncertain只能称为候选或证据不足，'
                     '不可改写为确定同型、同错因或先修关系；材料相同不代表题型相同。'
                     '没有返回足够题目就说明数量不足，不自行编题补齐检索结果。'
                     'legacy_candidate仅为旧索引题面匹配，尚未作语义关系核验。'
                     '将关系类型译成清晰中文，不向用户展示内部哈希或版本编号。')
            notices = '\n'.join(state.get('retrieval_warnings') or [])
            context_str = rules + ('\n检索说明：' + notices if notices else '') + '\n\n' + context_str

        # 3. 格式化历史对话
        if not state.get('history_compressed'):
            history_str, char_budget = self._format_chat_history(
                state.get("history") or [], char_budget
            )

        plan = state.get('request_plan') or {}
        if plan.get('action') == 'learn' and plan.get('target') == 'document':
            graph, _ = self._format_kg_triples(state.get('kg_triples') or [], char_budget)
            for namespace, name in state.get('knowledge_library_names', {}).items():
                graph = graph.replace(namespace, name)
            return KNOWLEDGE_LEARN_PROMPT.format(
                question=question, history=history_str or '暂无历史对话',
                context=(context_str + ('\n\n知识图谱关联：\n' + graph if graph else '')) or '无参考内容',
                learning_options=json.dumps({key: value for key, value in (plan.get('review') or {}).items()
                                            if value is not None}, ensure_ascii=False),
            )

        # 4. 格式化图谱关系
        graph_str, char_budget = self._format_kg_triples(
            state.get("kg_triples") or [], char_budget
        )

        # 5. 组装提示词
        return ANSWER_PROMPT.format(
            context=context_str or "无参考内容",
            history=history_str if history_str else "暂无历史对话",
            item_names=", ".join(item_names),
            graph_relation_description=graph_str or "无图谱关系",
            question=question,
        )

    def _format_chat_history(self, chat_history: List[Dict], char_budget: int) -> Tuple[str, int]:
        formatted_lines = []
        used_chars = 0

        role_label_map = {"user": "用户", "assistant": "助手"}

        for message in chat_history:
            role = message.get("role", "")
            text = message.get("text", "")
            if not text or role not in role_label_map:
                continue

            formatted_line = f"{role_label_map[role]}: {text}"
            if used_chars + len(formatted_line) + 1 > char_budget:
                break

            formatted_lines.append(formatted_line)
            used_chars += len(formatted_line) + 1

        return "\n".join(formatted_lines), char_budget - used_chars

    def _format_reranked_docs(self, reranked_docs: List[Dict], char_budget: int) -> Tuple[str, int]:
        formatted_lines = []
        used_chars = 0

        for idx, doc in enumerate(reranked_docs, 1):
            content = doc.get("content", "").strip()
            if doc.get('storage_prefix'):
                from knowledge.services.document_library_service import resolve_asset_urls
                content = resolve_asset_urls(content, doc['storage_prefix'])
            if not content:
                continue

            meta_tags = [f"[{idx}]"]
            #错题链接由真实检索ID构造，交给业务前端定位原题。
            if doc.get('source_type') == 'wrong_entry' and doc.get('notebook_id') and doc.get('entry_id'):
                doc = {**doc, 'url': entry_link(doc['notebook_id'], doc['entry_id'])}
            for field, template in [
                ("source", "[source={}]"), ("chunk_id", "[chunk_id={}]"),
                ("url", "[url={}]"), ("title", "[title={}]"),
                ("source_type", "[source_type={}]"), ("entry_id", "[entry_id={}]"),
            ]:
                field_value = str(doc.get(field, "")).strip()
                if field_value:
                    meta_tags.append(template.format(field_value))

            relevance_score = doc.get("score")
            if relevance_score is not None:
                meta_tags.append(f"[score={float(relevance_score):.4f}]")

            doc_entry = " ".join(meta_tags) + "\n" + content

            if used_chars + len(doc_entry) > char_budget:
                break

            formatted_lines.append(doc_entry)
            used_chars += len(doc_entry) + 2

        return "\n\n".join(formatted_lines), char_budget - used_chars

    @staticmethod
    def _format_kg_triples(kg_triples: List, char_budget: int) -> Tuple[str, int]:
        formatted_lines = []
        used_chars = 0
        for triple in kg_triples:
            triple_text = (str(triple) if triple is not None else "").strip()
            if not triple_text:
                continue
            if used_chars + len(triple_text) > char_budget:
                break
            formatted_lines.append(triple_text)
            used_chars += len(triple_text) + 1
        return "\n".join(formatted_lines), char_budget - used_chars

    def _invoke_generate(self, prompt: str) -> str:
        self.log_step("generate", "生成答案")
        llm_client = get_llm_client()
        if llm_client is None:
            raise ValueError("LLM 客户端初始化失败")
        try:
            response = llm_client.invoke(prompt)
            return response.content
        except Exception as e:
            self.logger.error(f"生成回答出错: {e}")
            raise

    def _stream_generate(self, llm_client, prompt, task_id):
        """流式生成，逐块推送 delta，返回完整答案。"""
        accumulated_answer = ""
        try:
            for chunk in llm_client.stream(prompt):
                delta_text = getattr(chunk, "content", "") or ""
                if delta_text:
                    accumulated_answer += delta_text
                    push_sse_event(task_id, "delta", {"delta": delta_text})
        except Exception as e:
            self.logger.error(f"流式生成出错: {e}")
            raise
        return accumulated_answer

    # ★ 新增方法
    def _write_history(self, state: QueryGraphState):
        session_id = state["session_id"]
        rewritten_query = state.get("rewritten_query", "") or state.get("original_query", "")
        item_names = state.get("item_names") or []
        #1.获取本轮任务范围&检索到的题目ID
        #只有唯一题目时保存当前题目，多题结果不能自动选择其中一题
        context = state.get('task_context') or {}
        if context.get('target') == 'wrong_entry' and not context.get('current_question'):
            entries = {row['entry_id'] for row in state.get('reranked_docs', []) if row.get('entry_id')}
            if len(entries) == 1:
                context['current_question'] = {'id': entries.pop()}
                state['task_context'] = context
        try:
            # 1. 写用户问题
            save_chat_message(
                session_id=session_id,
                role="user",
                text=state["original_query"],
                rewritten_query=rewritten_query,
                item_names=item_names,
                user_id=state.get('user_id') or None,
            )
            # 2. AI回复（假的+真的）
            if state.get("answer"):
                save_chat_message(
                    session_id=session_id,
                    role="assistant",
                    text=state["answer"],  # 模型的输出
                    rewritten_query=rewritten_query,
                    item_names=item_names,
                    user_id=state.get('user_id') or None,
                    task_context=state.get('task_context') or {},
                    pending_request=state.get('pending_request') or {},
                )
        except Exception as e:
            self.logger.warning(f"写入历史记录失败: {e}")

