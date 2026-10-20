from knowledge.processor.query_process.base import BaseNode
from knowledge.processor.query_process.state import QueryGraphState
from knowledge.utils.mongo_history_util import get_recent_messages


class HistoryLoadNode(BaseNode):
    """
    HistoryLoadNode主要职责：

    1. 按用户和会话读取最近对话
    2. 获取最新助手消息中保存的任务范围
    3. 更新history和active_context，返回state
    """

    name = 'history_load_node'

    def process(self, state: QueryGraphState) -> QueryGraphState:
        #1.获取最近对话
        if not state.get('history_loaded'):
            history = state.get('history') or []
            #1.1未提供历史时，按用户和会话从MongoDB读取
            if not history and state.get('session_id'):
                try:
                    history = get_recent_messages(
                        state['session_id'], limit=None, user_id=state.get('user_id') or None,
                        after_message_id=(state.get('running_summary') or {}).get('last_source_message_id'),
                    )
                except Exception as e:
                    self.logger.warning(f'读取历史失败：{e}')
            #1.2更新历史对话
            state['history'] = history
            #1.3只恢复最新助手消息的待确认任务，空值表示已经完成或取消
            if not state.get('checkpoint_loaded'):
                for row in reversed(history):
                    if row.get('role') == 'assistant':
                        state['pending_request'] = row.get('pending_request') or {}
                        break
            #2.获取上轮已确认的任务范围
            #最新消息的空范围表示旧任务已结束，不能继续查找更旧的范围
            if not state.get('checkpoint_loaded'):
                for row in reversed(history):
                    if row.get('role') == 'assistant' and isinstance(row.get('task_context'), dict):
                        state['active_context'] = row['task_context']
                        break

        #3.更新&返回state
        state['history_loaded'] = True
        return state
