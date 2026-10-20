"""查询流程节点基类

定义统一的节点接口规范，提供通用功能。
"""

from abc import ABC, abstractmethod
from typing import TypeVar, Optional
import logging

from knowledge.processor.query_process.config import QueryConfig, get_config
from knowledge.processor.query_process.exceptions import QueryProcessError
from knowledge.utils.sse_util import push_sse_event, SSEEvent
from knowledge.utils.task_util import (
    add_running_task, add_done_task, get_done_task_list,
    get_running_task_list, get_task_status,
)

T = TypeVar("T")  # 泛型状态类型


class BaseNode(ABC):
    """查询流程节点基类。

    所有节点类都应继承此基类，实现 process 方法。
    基类提供统一的日志、任务追踪和错误处理。

    Attributes:
        name: 节点名称，子类应覆盖。
        config: 配置对象。
        logger: 日志记录器。

    Example:
        >>> class MyNode(BaseNode):
        ...     name = "my_node"
        ...
        ...     def process(self, state):
        ...         # 实现具体逻辑
        ...         return state
        ...
        >>> # 作为 LangGraph 节点使用
        >>> node = MyNode()
        >>> workflow.add_node("my_node", node)
    """

    name: str = "base_node"

    def __init__(self, config: Optional[QueryConfig] = None):
        """初始化节点。

        Args:
            config: 配置对象，默认使用全局配置。
        """
        self.config = config or get_config()
        self.logger = logging.getLogger(f"query.{self.name}")

    def __call__(self, state: T) -> T:
        """节点执行入口。

        LangGraph 调用节点时会调用此方法。
        提供统一的日志输出、任务追踪和异常处理。

        Args:
            state: 图状态字典。

        Returns:
            更新后的状态字典。

        Raises:
            QueryProcessError: 节点执行失败时抛出。
        """
        task_id = state.get("task_id", "")
        is_stream = state.get("is_stream", False)

        try:
            self.logger.info(f"--- {self.name} 开始 ---")
            if task_id:
                add_running_task(task_id, self.name)
                if is_stream:
                    self._push_progress(task_id)
                    self._push_summary(state, 'start')
            result = self.process(state)
            self.logger.info(f"--- {self.name} 完成 ---")
            if task_id:
                add_done_task(task_id, self.name)
                if is_stream:
                    self._push_summary(result, 'done')
                    self._push_progress(task_id)
            return result
        except Exception as e:
            self.logger.error(f"{self.name} 执行失败: {e}")
            raise QueryProcessError(
                message=str(e),
                node_name=self.name,
                cause=e
            )

    @staticmethod
    def _push_progress(task_id: str):
        push_sse_event(task_id, SSEEvent.PROGRESS, {
            "status": get_task_status(task_id),
            "done_list": get_done_task_list(task_id),
            "running_list": get_running_task_list(task_id),
        })

    def _push_summary(self, state, phase: str):
        """根据实际执行阶段生成简短说明，不传递模型内部思考或提示词。"""
        #1.按节点提供固定的用户说明
        start_messages = {
            'history_load_node': '正在读取最近对话，理解当前问题的上下文。',
            'history_compress_node': '正在整理对话上下文，保留摘要和近期消息。',
            'intent_router_node': '正在判断问题需要普通回答、资料检索还是学习统计。',
            'request_parse_node': '正在结合上下文理解本次请求。',
            'scope_resolve_node': '正在确认错题本和已入库的检索范围。',
            'item_name_confirm_node': '正在定位相关学习主题和资料。',
            'vector_search_node': '正在搜索相关教学资料。',
            'hyde_search_node': '正在补充检索关键词，寻找相关教学内容。',
            'knowledge_graph_search_node': '正在查询知识点及其关联关系。',
            'mcp_search_node': '正在尝试搜索相关网络资料。',
            'wrong_entry_search_node': '正在检索当前用户的相关错题。',
            'knowledge_learn_node': '正在根据对话中的学习主题检索知识库资料。',
            'rerank_node': '正在比较检索内容与问题的相关性。',
            'llm_node': '正在整理回答，随后逐段输出。',
            'stats_node': '正在根据筛选条件查询当前账号的真实学习记录。',
            'review_plan_node': '正在读取待复习题目，并结合真实作答记录和教学依据确定复习顺序。',
        }
        message = start_messages.get(self.name, '') if phase == 'start' else ''

        #2.完成后的说明以实际路由和结果为准
        if phase == 'done':
            if self.name in ('intent_router_node', 'dispatch_node'):
                message = {
                    'chat': '这个问题进入普通对话分支。',
                    'rag': '这个问题进入学习资料或错题检索分支。',
                    'stats': '这个问题需要真实学习记录，进入统计查询分支。',
                    'review': '这个问题进入复习计划或错题知识点学习分支。',
                    'clarify': '需要补充条件或确认可用范围，请查看回复。',
                }.get(state.get('route'), '')
            elif self.name == 'retrieval_router_node':
                if state.get('answer'):
                    message = '个人错题检索需要先提供已验证的登录身份。'
                elif state.get('search_scope') == 'wrong_entry':
                    message = '已选择个人错题检索，结果仅限当前用户。'
                else:
                    message = '已选择教学资料检索。'
            elif self.name == 'rerank_node':
                count = len(state.get('reranked_docs') or [])
                message = f'已选出{count}段相关内容，正在据此组织回答。' if count else (
                    '没有找到可用的参考内容，回答会说明资料不足之处。'
                )
            elif self.name == 'stats_node':
                message = '已取得MySQL统计结果，正在整理回答。' if state.get('stats_result') else '统计查询需要补充条件或重新登录，请查看回复。'
            elif self.name == 'review_plan_node':
                result = state.get('review_result') or {}
                message = (f'已选出{result["selected_count"]}道题，正在组织复习步骤或知识点讲解。'
                           if result else '尚未取得可用的复习题目，请查看回复。')
        if self.name == 'answer_output_node' and phase == 'start':
            message = '正在输出已整理的回复。' if state.get('answer') else '正在结合参考内容整理讲解，并逐段输出。'

        #3.独立事件展示，与答案delta分开
        if message:
            push_sse_event(state['task_id'], SSEEvent.SUMMARY, {
                'node': self.name, 'phase': phase, 'text': message,
            })

    @abstractmethod
    def process(self, state: T) -> T:
        """节点核心处理逻辑。

        子类必须实现此方法。

        Args:
            state: 图状态字典。

        Returns:
            更新后的状态字典。
        """
        pass

    def log_step(self, step_name: str, message: str = ""):
        """记录步骤日志。

        Args:
            step_name: 步骤名称。
            message: 附加信息。
        """
        log_msg = f"[{step_name}]"
        if message:
            log_msg += f" {message}"
        self.logger.info(log_msg)




def setup_logging(level: int = logging.INFO):
    """配置查询流程日志。

    Args:
        level: 日志级别，默认 INFO。
    """
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
