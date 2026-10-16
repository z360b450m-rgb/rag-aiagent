from knowledge.processor.query_process.base import BaseNode
from knowledge.processor.query_process.state import QueryGraphState
from knowledge.utils.notebook_scope_util import load_notebook_catalog


class ScopeResolveNode(BaseNode):
    """
    ScopeResolveNode主要职责：

    1. 获取请求解析结果和上轮已确认的任务范围
    2. 从业务后端查询错题本和入库清单，匹配真实ID
    3. 更新知识库、错题本和当前题目范围，返回state
    """

    name = 'scope_resolve_node'

    def process(self, state: QueryGraphState) -> QueryGraphState:
        #1.获取请求解析结果&校验查询条件
        plan = state['request_plan']
        state['task_context'] = {}
        #1.1短回复尚未选定操作时直接输出，保留原任务；取消后结束原任务
        if state.get('pending_handled') and state.get('answer'):
            if state.get('pending_request'):
                state['task_context'] = state.get('active_context') or {}
            return state
        #1.2需要澄清时，保留上轮范围并直接返回
        if plan['needs_clarification']:
            state['answer'] = plan['clarification']
            state['task_context'] = state.get('active_context') or {}
            return state
        #1.3资料学习独立保存范围，不依赖错题本或复习记录。
        if plan['target'] == 'document' and (plan['action'] == 'learn' or state.get('kb_ids')):
            previous = state.get('active_context') or {}
            selected = state.get('kb_ids') or []
            if plan['is_followup'] and previous.get('target') == 'document' and not selected:
                selected = previous.get('kb_ids') or []
            if selected and not state.get('user_id'):
                state['answer'] = '学习所选知识库需要登录，请先登录后重试。'
                return state
            state['kb_ids'] = selected
            state['notebook_ids'] = []
            state['current_question'] = None
            continuing = (plan['is_followup'] and previous.get('task_type') == 'knowledge_learning'
                          and set(selected) == set(previous.get('kb_ids') or []))
            options = dict(previous.get('learning_options') or {}) if continuing else {}
            options.update({key: value for key, value in (plan.get('review') or {}).items() if value is not None})
            if plan['action'] == 'learn':
                plan['review'] = options
            state['task_context'] = {'target': 'document',
                'task_type': 'knowledge_learning' if plan['action'] == 'learn' else 'document',
                'kb_ids': selected, 'notebook_ids': [], 'current_question': None,
                'learning_options': options if plan['action'] == 'learn' else {}}
            return state
        #1.4普通对话和资料检索不查询错题本目录
        if plan['target'] != 'wrong_entry':
            return state
        #1.4个人错题查询需要已验证的用户身份
        if not state.get('user_id'):
            state['answer'] = '查询个人错题或学习记录需要登录，请先在错题系统登录。'
            return state
        if state.get('entry_request'):
            # 显式单题操作不依赖向量入库；归属和正文由复习节点用登录凭证读取。
            state['notebook_ids'] = []
            state['kb_ids'] = []
            state['task_context'] = {'target': 'wrong_entry', 'notebook_name': '',
                'notebook_ids': [], 'kb_ids': [], 'current_question': None}
            return state
        #2.获取当前选择&上轮任务范围
        previous = state.get('active_context') or {}
        name = plan['notebook_name']
        selected = state.get('kb_ids') or []
        inherited = plan['is_followup'] and previous.get('target') == 'wrong_entry'
        business_review = plan['action'] in ('review_plan', 'learn')
        if business_review and selected and previous.get('kb_ids') and set(selected) != set(previous['kb_ids']):
            inherited = False
        #2.1追问同一个错题本时，继承上轮知识库范围
        if inherited and not selected and (not name or name == previous.get('notebook_name')):
            selected = previous.get('kb_ids', [])
        #2.2没有指定错题本的统计，交给统计节点查询业务数据
        if plan['action'] in ('statistics', 'list') and not name and not inherited:
            return state
        if business_review and not name and not inherited and not selected:
            state['task_context'] = {'target': 'wrong_entry', 'notebook_name': '',
                'notebook_ids': [], 'kb_ids': [], 'current_question': None}
            return state
        #3.获取登录凭证&查询业务目录
        #内部调用可以直接传入可信范围，公开请求需要业务后端校验
        token = state.get('stats_access_token', '')
        if not token:
            if name:
                state['answer'] = '定位错题本需要登录业务服务，请通过错题系统发起查询。'
            return state
        #3.1查询当前用户的错题本和手动入库清单
        try:
            catalog = state.get('scope_catalog') or load_notebook_catalog(token)
        except Exception:
            state['answer'] = '暂时无法读取错题本和入库范围，请稍后重试。'
            return state
        #3.2获取目录中的错题本和索引记录
        books = catalog['items']
        indexes = catalog['indexes']
        #4.匹配错题本名称&解析错题本ID
        matches = [row for row in books if name and row['name'].strip() == name]
        if name and not matches:
            state['answer'] = f'没有找到名为“{name}”的错题本，请确认名称。'
            return state
        #4.1存在同名错题本时，通过选中的知识库缩小范围
        if len(matches) > 1 and selected:
            book_ids = {row['notebook_id'] for row in indexes if row['kb_id'] in selected}
            matches = [row for row in matches if row['id'] in book_ids]
        #4.2用户选择的同名错题本必须仍属于当前用户和所选知识库
        choice_ids = state.get('choice_notebook_ids') or []
        if choice_ids:
            matches = [row for row in matches if row['id'] in choice_ids]
        if name and len(matches) != 1:
            state['answer'] = '错题本名称对应多个或不匹配的范围，请选择对应知识库并明确错题本。'
            state['scope_candidates'] = matches
            return state
        #4.3获取当前错题本ID，追问未指定名称时继承上轮ID
        notebook_ids = [matches[0]['id']] if matches else []
        if inherited and not name:
            notebook_ids = previous.get('notebook_ids', [])
            if not selected:
                selected = previous.get('kb_ids', [])
        #4.4校验继承的错题本仍在当前用户目录中
        if notebook_ids and not set(notebook_ids).issubset({row['id'] for row in books}):
            state['answer'] = '上轮错题本已不可用，请重新指定错题本。'
            return state
        if business_review and selected:
            #复习查询业务数据，不要求成功入库；选择仍必须对应当前用户的实际错题本。
            selected_book_ids = {row['notebook_id'] for row in indexes if row['kb_id'] in selected}
            selected_book_ids &= {row['id'] for row in books}
            if not selected_book_ids or (notebook_ids and not set(notebook_ids).issubset(selected_book_ids)):
                state['answer'] = '当前知识库选择没有对应的可用错题本，或与指定错题本不匹配，请重新选择范围。'
                return state
            notebook_ids = notebook_ids or sorted(selected_book_ids)
        #4.5保存已确认的错题本范围，未入库时也能继续追问
        resolved_name = matches[0]['name'] if matches else previous.get('notebook_name', '') if inherited else ''
        state['task_context'] = {'target': 'wrong_entry', 'notebook_name': resolved_name,
            'notebook_ids': notebook_ids, 'kb_ids': selected, 'current_question': None}
        #5.获取RAG可用的索引范围
        #统计查询原始业务数据，RAG只检索已经执行入库的内容
        if plan['action'] not in ('statistics', 'list', 'review_plan', 'learn'):
            #5.1按错题本和知识库筛选存在成功索引的记录
            available = [row for row in indexes if row['indexed_count'] > 0
                         and (not notebook_ids or row['notebook_id'] in notebook_ids)
                         and (not selected or row['kb_id'] in selected)]
            if not available:
                state['answer'] = '该范围没有可检索的错题索引，请先在知识库中对对应错题本执行入库。'
                return state
            #5.2更新知识库和错题本ID，供错题搜索节点过滤
            state['kb_ids'] = sorted({row['kb_id'] for row in available})
            state['notebook_ids'] = notebook_ids
            #5.3知识库概览使用实际入库的错题本作为对象，避免继续解释“仓库”一词
            if plan['action'] == 'overview' and selected and not name and not inherited:
                scope_ids = {row['notebook_id'] for row in available}
                scope_names = [row['name'] for row in books if row['id'] in scope_ids]
                state['rewritten_query'] = (f'根据检索到的错题内容，介绍当前选中的学习知识库'
                    f'（包含错题本：{"、".join(scope_names)}）。用户的具体要求：{state["rewritten_query"]}')
        #6.补齐追问中的当前题目&错题本名称
        #6.1知识库范围未变化时，继承上轮已确认的题目
        if inherited and not business_review and not state.get('current_question') and not name:
            if not selected or set(selected) == set(previous.get('kb_ids', [])):
                state['current_question'] = previous.get('current_question')
        #6.2将已确认的错题本名称补入检索问题
        if resolved_name and resolved_name not in state['rewritten_query']:
            state['rewritten_query'] = f'在错题本“{resolved_name}”中，{state["rewritten_query"]}'
        #7.更新&返回state
        state['task_context'] = {'target': 'wrong_entry', 'notebook_name': resolved_name,
            'notebook_ids': notebook_ids, 'kb_ids': state.get('kb_ids') or [],
            'current_question': state.get('current_question')}
        if business_review:
            state['notebook_ids'] = notebook_ids
            state['kb_ids'] = selected
            state['task_context']['kb_ids'] = selected
            state['current_question'] = None
            state['task_context']['current_question'] = None
        return state
