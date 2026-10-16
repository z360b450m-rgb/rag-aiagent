import copy
import uuid

from knowledge.processor.query_process.base import BaseNode
from knowledge.processor.query_process.state import QueryGraphState
from knowledge.utils.clarification_util import public_choices


class ClarificationNode(BaseNode):
    """
    ClarificationNode主要职责：

    1. 获取需要确认的问题和可执行操作
    2. 保存待确认任务和回答选项
    3. 更新澄清答案，返回state
    """

    name = 'clarification_node'
    max_options = 4

    def process(self, state: QueryGraphState) -> QueryGraphState:
        #1.已处理的短回复保留其结果，不重复生成选项
        if state.get('pending_handled') or not state.get('answer'):
            return state
        plan = state['request_plan']
        #2.只为澄清和范围消歧生成操作，不为登录或服务故障生成无效任务
        candidates = state.get('scope_candidates') or []
        if not plan['needs_clarification'] and not candidates:
            state['pending_request'] = {}
            return state
        options = []
        #2.1同名错题本使用业务目录提供的真实ID区分
        for row in candidates[:self.max_options - 1]:
            action = copy.deepcopy(plan)
            action.update(notebook_name=row['name'], needs_clarification=False, clarification='',
                          clarification_options=[], clarification_kind='choose')
            options.append({'label': f'查询“{row["name"][:50]}”（{row["id"][:8]}）',
                'text': f'选择错题本“{row["name"]}”（{row["id"][:8]}）',
                'plan': action, 'notebook_ids': [row['id']]})
        #2.2模型只提供操作和名称，执行前仍由ScopeResolveNode校验范围
        if not options:
            for choice in plan.get('clarification_options', [])[:self.max_options - 1]:
                action = {key: value for key, value in choice.items() if key != 'label'}
                action.update(is_followup=True, needs_clarification=False, clarification='',
                              clarification_options=[], clarification_kind='choose')
                options.append({'label': choice['label'], 'text': choice['query'], 'plan': action})
        #2.3无有效模型选项时提供通用操作，不能虚构错题本或知识库
        if not options:
            if state.get('kb_ids'):
                suggestions = [('学习知识库内容', f'根据最近对话和当前需求学习所选知识库中的相关知识点：{state["original_query"]}', 'learn', 'document'),
                               ('查找相关错题', f'在当前知识库中查找相关错题：{state["original_query"]}', 'search', 'wrong_entry')]
            else:
                suggestions = [('查询我的错题', f'查找相关的个人错题：{state["original_query"]}', 'search', 'wrong_entry'),
                               ('回答通用知识问题', f'作为通用知识问题解释：{state["original_query"]}', 'chat', 'general')]
            for label, query, action, target in suggestions:
                query = query[:2000]
                options.append({'label': label, 'text': query, 'plan': {
                    'action': action, 'target': target, 'notebook_name': '', 'query': query,
                    'is_followup': True, 'needs_clarification': False, 'clarification': '',
                    'clarification_options': [], 'clarification_kind': 'choose'}})
        #3.添加取消操作，按显示顺序分配序号
        options.append({'label': '取消这次请求', 'text': '取消这次请求', 'cancel': True})
        for index, row in enumerate(options, 1):
            row['id'] = str(index)
        #只有明确的确认问句才允许“是的”直接执行第一个操作
        default = '1' if plan.get('clarification_kind') == 'confirm' and plan.get('clarification_options') and not candidates else None
        pending = {'id': str(uuid.uuid4()), 'question': state['answer'],
            'original_query': state['original_query'], 'options': options,
            'default_option_id': default, 'kb_ids': state.get('kb_ids') or [],
            'task_context': state.get('task_context') or state.get('active_context') or {}}
        #4.更新&返回state
        state['pending_request'] = pending
        state['clarification_choices'] = public_choices(pending)
        return state
