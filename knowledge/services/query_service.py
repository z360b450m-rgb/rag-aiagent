"""查询业务服务"""

import uuid
import logging
from typing import List, Dict, Any
from knowledge.core.env import load_project_env
from knowledge.core.tracing import graph_trace_config

from knowledge.processor.query_process.state import create_default_state
from knowledge.utils.task_util import update_task_status, get_task_result, \
    get_task_status, get_done_task_list, get_running_task_list, \
    TASK_STATUS_PROCESSING, TASK_STATUS_COMPLETED, TASK_STATUS_FAILED, set_task_result
from knowledge.utils.sse_util import create_sse_queue, push_sse_event
from knowledge.utils.query_checkpoint_util import query_thread_id, query_session_lock

logger = logging.getLogger(__name__)
load_project_env()


class QueryService:

    def generate_session_id(self) -> str:
        return str(uuid.uuid4())

    def generate_task_id(self) -> str:
        return str(uuid.uuid4())

    def submit_query(self, task_id: str, is_stream: bool):
        """提交查询任务：更新状态 + 流式模式创建 SSE 队列。"""
        update_task_status(task_id, TASK_STATUS_PROCESSING)
        if is_stream:
            create_sse_queue(task_id)

    def run_query_graph(self, task_id: str, session_id: str, user_query: str, is_stream: bool,
                        *, user_id: str = '', current_question=None, search_scope: str = '',
                        stats_access_token: str = '', kb_ids=None, entry_request=None):
        """执行 LangGraph 查询流程。"""
        try:
            from knowledge.processor.query_process.main_graph import get_checkpoint_query_app

            default_state = create_default_state(
                original_query=user_query, session_id=session_id,
                task_id=task_id, is_stream=is_stream,
                user_id=user_id, current_question=current_question, search_scope=search_scope,
                kb_ids=kb_ids or [],
                entry_request=entry_request,
            )
            config = graph_trace_config("knowledge-query", task_id, session_id=session_id)
            config['configurable'] = {'thread_id': query_thread_id(session_id, user_id)}
            with query_session_lock(session_id, user_id):
                query_app = get_checkpoint_query_app()
                previous = query_app.get_state(config).values
                if previous:
                    default_state.update(
                        checkpoint_loaded=True,
                        active_context=previous.get('task_context') or {},
                        pending_request=previous.get('pending_request') or {},
                        running_summary=previous.get('running_summary') or {},
                    )
                query_app.invoke(default_state, config=config,
                                 context={'stats_access_token': stats_access_token})
        except Exception as e:
            logger.error(f"查询流程执行失败: {e}", exc_info=True)
            set_task_result(task_id, "error", str(e))
            update_task_status(task_id, TASK_STATUS_FAILED)
            if is_stream:
                push_sse_event(task_id, "error", {"error": str(e)})
        else:
            update_task_status(task_id, TASK_STATUS_COMPLETED)
        finally:
            if is_stream:
                push_sse_event(task_id, "progress", {
                    "status": get_task_status(task_id),
                    "done_list": get_done_task_list(task_id),
                    "running_list": get_running_task_list(task_id),
                })

    def get_answer(self, task_id: str) -> str:
        return get_task_result(task_id, "answer", "")

    def get_error(self, task_id: str) -> str:
        return get_task_result(task_id, "error", "")

    def get_choices(self, task_id: str) -> list:
        #1.只返回回答文字，不暴露服务端任务计划
        return get_task_result(task_id, 'clarification_choices', [])

    def get_history(self, session_id: str, limit: int = 50, user_id: str = '') -> List[Dict[str, Any]]:
        from knowledge.utils.mongo_history_util import get_recent_messages
        records = get_recent_messages(session_id, limit=limit, user_id=user_id or None)
        return [
            {
                "_id": str(r.get("_id", "")),
                "session_id": r.get("session_id", ""),
                "role": r.get("role", ""),
                "text": r.get("text", ""),
                "rewritten_query": r.get("rewritten_query", ""),
                "item_names": r.get("item_names", []),
                "ts": r.get("ts"),
            }
            for r in records
        ]

    def clear_history(self, session_id: str, user_id: str = '') -> int:
        from knowledge.utils.mongo_history_util import clear_history
        with query_session_lock(session_id, user_id):
            return clear_history(session_id, user_id=user_id or None)
