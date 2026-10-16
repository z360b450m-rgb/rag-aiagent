import copy
import re


def normalize_reply(text: str) -> str:
    #1.去除短回复中的空白和句末标点
    return re.sub(r'[\s，。！？,.!?：:]', '', text).lower()


def resume_pending_request(state: dict) -> bool:
    """
    继续处理待确认任务

    Args:
        state: 当前问题、历史和待确认任务

    Returns:
        是否已处理本轮短回复，未匹配时继续正常请求解析
    """
    #1.获取待确认任务和本轮回复
    pending = copy.deepcopy(state.get('pending_request') or {})
    options = pending.get('options') or []
    if not options:
        return False
    reply = normalize_reply(state['original_query'])
    option = None
    #2.匹配选项文字和序号
    for candidate in options:
        if reply in (normalize_reply(candidate['label']), normalize_reply(candidate['text'])):
            option = candidate
            break
    number = re.fullmatch(r'(?:选|选择)?第?([1-4一二三四])(?:个|项|条)?', reply)
    if not option and number:
        index = '一二三四'.find(number.group(1)) + 1 if number.group(1) in '一二三四' else int(number.group(1))
        if index <= len(options):
            option = options[index - 1]
    #3.处理确认、否定和取消
    if reply in ('取消', '算了', '不用了', '不需要', 'cancel'):
        state['answer'] = '已取消这次请求，你可以直接提出新的问题。'
    elif not option and reply in ('是', '是的', '对', '对的', '没错', '好的', '好', '确认', '就这个', '可以', '嗯', 'yes', 'ok'):
        option = next((row for row in options if row['id'] == pending.get('default_option_id')), None)
        if not option:
            state['answer'] = '这次有多个可选操作，请点击下面的回答，或回复具体序号，例如“第二个”。'
    elif not option and reply in ('不是', '不对', '否', 'no'):
        default = pending.get('default_option_id')
        pending['options'] = [row for row in options if row['id'] != default]
        for index, row in enumerate(pending['options'], 1):
            row['id'] = str(index)
        pending['default_option_id'] = None
        state['answer'] = '好的，请选择你实际想执行的操作，或直接说明你的需求。'
    elif not option and number:
        state['answer'] = '这个序号没有对应选项，请选择下面的回答。'
    elif not option:
        return False
    #4.已选中的任务重新经过范围校验，不能直接执行模型生成的ID
    if option:
        if option.get('cancel'):
            state['answer'] = '已取消这次请求，你可以直接提出新的问题。'
        else:
            selected = state.get('kb_ids') or []
            saved = pending.get('kb_ids') or []
            if selected and saved and set(selected) != set(saved):
                state['answer'] = '知识库选择已经变化，请按当前选择重新提出你的请求。'
            else:
                state['request_plan'] = copy.deepcopy(option['plan'])
                state['request_plan']['is_followup'] = True
                state['rewritten_query'] = option['plan']['query']
                state['active_context'] = pending.get('task_context') or state.get('active_context') or {}
                state['kb_ids'] = selected or saved
                state['choice_notebook_ids'] = option.get('notebook_ids') or []
    #5.未选定操作时保留待确认任务，取消或成功选择后清空
    if state.get('answer'):
        retained = not option and reply not in ('取消', '算了', '不用了', '不需要', 'cancel')
        state['request_plan'] = {'action': 'chat', 'target': 'general', 'notebook_name': '',
            'query': state['original_query'], 'is_followup': True,
            'needs_clarification': False, 'clarification': ''}
        state['pending_request'] = pending if retained else {}
        state['clarification_choices'] = public_choices(state['pending_request'])
    else:
        state['pending_request'] = {}
    state['pending_handled'] = True
    return True


def public_choices(pending: dict) -> list:
    #1.前端只接收选项文字，计划和范围留在服务端
    return [{'id': row['id'], 'label': row['label'], 'text': row['text']}
            for row in pending.get('options', [])]
