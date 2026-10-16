from knowledge.processor.query_process.base import BaseNode
from knowledge.processor.query_process.state import QueryGraphState


class DispatchNode(BaseNode):
    """
    DispatchNode主要职责：

    1. 获取请求解析结果和范围校验结果
    2. 确定普通对话、错题检索、资料检索或统计路径
    3. 更新route和search_scope，返回state
    """

    name = 'dispatch_node'

    def process(self, state: QueryGraphState) -> QueryGraphState:
        #1.获取请求解析结果
        plan = state['request_plan']

        #2.根据操作和对象确定业务路径
        #2.1已有澄清或范围提示时，直接进入统一输出
        if state.get('answer'):
            state['route'] = 'clarify'
        #2.2复习计划和基于错题的知识点学习进入专用分支
        elif plan['action'] in ('review_plan', 'learn') and plan['target'] == 'wrong_entry':
            state['route'] = 'review'
            state['search_scope'] = 'wrong_entry'
        #2.3数量、趋势和业务列表进入统计节点
        elif plan['action'] in ('statistics', 'list'):
            state['route'] = 'stats'
        #2.3错题和资料查询进入RAG，并设置检索集合范围
        elif plan['target'] in ('wrong_entry', 'document'):
            state['route'] = 'rag'
            state['search_scope'] = plan['target']
        #2.4其他请求进入普通对话，清空旧检索范围
        else:
            state['route'] = 'chat'
            state['search_scope'] = ''
        #3.记录分流结果&返回state
        self.logger.info('请求分流：action=%s target=%s route=%s',
                         plan['action'], plan['target'], state['route'])
        return state
