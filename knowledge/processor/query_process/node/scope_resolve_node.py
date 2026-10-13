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
        #1.1需要澄清时，保留上轮范围并直接返回
        if plan['needs_clarification']:
            state['answer'] = plan['clarification']
            state['task_context'] = state.get('active_context') or {}
            return state
        #1.2普通对话和资料检索不查询错题本目录
        if plan['target'] != 'wrong_entry':
            return state
        #1.3个人错题查询需要已验证的用户身份
        if not state.get('user_id'):
            state['answer'] = '查询个人错题或学习记录需要登录，请先在错题系统登录。'
            return state
        #2.获取当前选择&上轮任务范围
        previous = state.get('active_context') or {}
        name = plan['notebook_name']
        selected = state.get('kb_ids') or []
        inherited = plan['is_followup'] and previous.get('target') == 'wrong_entry'
        #2.1追问同一个错题本时，继承上轮知识库范围
        if inherited and not selected and (not name or name == previous.get('notebook_name')):
            selected = previous.get('kb_ids', [])
        #2.2没有指定错题本的统计，交给统计节点查询业务数据
        if plan['action'] in ('statistics', 'list') and not name and not inherited:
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
            catalog = load_notebook_catalog(token)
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
        if name and len(matches) != 1:
            state['answer'] = '错题本名称对应多个或不匹配的范围，请选择对应知识库并明确错题本。'
            return state
        #4.2获取当前错题本ID，追问未指定名称时继承上轮ID
        notebook_ids = [matches[0]['id']] if matches else []
        if inherited and not name:
            notebook_ids = previous.get('notebook_ids', [])
            if not selected:
                selected = previous.get('kb_ids', [])
        #4.3校验继承的错题本仍在当前用户目录中
        if notebook_ids and not set(notebook_ids).issubset({row['id'] for row in books}):
            state['answer'] = '上轮错题本已不可用，请重新指定错题本。'
            return state
        #4.4保存已确认的错题本范围，未入库时也能继续追问
        resolved_name = matches[0]['name'] if matches else previous.get('notebook_name', '') if inherited else ''
        state['task_context'] = {'target': 'wrong_entry', 'notebook_name': resolved_name,
            'notebook_ids': notebook_ids, 'kb_ids': selected, 'current_question': None}
        #5.获取RAG可用的索引范围
        #统计查询原始业务数据，RAG只检索已经执行入库的内容
        if plan['action'] not in ('statistics', 'list'):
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
        #6.补齐追问中的当前题目&错题本名称
        #6.1知识库范围未变化时，继承上轮已确认的题目
        if inherited and not state.get('current_question') and not name:
            if not selected or set(selected) == set(previous.get('kb_ids', [])):
                state['current_question'] = previous.get('current_question')
        #6.2将已确认的错题本名称补入检索问题
        if resolved_name and resolved_name not in state['rewritten_query']:
            state['rewritten_query'] = f'在错题本“{resolved_name}”中，{state["rewritten_query"]}'
        #7.更新&返回state
        state['task_context'] = {'target': 'wrong_entry', 'notebook_name': resolved_name,
            'notebook_ids': notebook_ids, 'kb_ids': state.get('kb_ids') or [],
            'current_question': state.get('current_question')}
        return state
