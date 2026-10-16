"""资料检索共用的用户和知识库过滤条件。"""
import json


def document_scope_filter(state):
    owner = state.get('user_id') or ''
    selected = state.get('kb_ids') or []
    if selected:
        if not owner:
            raise ValueError('检索所选知识库需要已验证的用户身份')
        return (f'user_id == {json.dumps(owner, ensure_ascii=False)} and '
                f'kb_id in {json.dumps(selected, ensure_ascii=False)}')
    return f'user_id in {json.dumps(list(dict.fromkeys([owner, ""])), ensure_ascii=False)}'
