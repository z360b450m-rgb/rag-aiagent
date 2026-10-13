from knowledge.processor.import_process.base import BaseNode
from knowledge.processor.import_process.state import ImportGraphState
from knowledge.processor.import_process.exceptions import ValidationError


class WrongEntryNode(BaseNode):
    """
    WrongEntryNode主要职责：

    1. 获取业务后端传入的用户、错题和题组数据
    2. 校验错题归属、题组和公共材料的关联
    3. 更新source_type，返回state
    """

    name = 'wrong_entry_node'

    def process(self, state: ImportGraphState) -> ImportGraphState:
        #1.获取用户和错题数据
        user_id = state.get('user_id')
        entries = state.get('entries')
        question_groups = state.get('question_groups', [])
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValidationError('user_id为空或者无效', self.name)
        if not isinstance(entries, list) or not entries:
            raise ValidationError('entries为空或者无效', self.name)
        if not isinstance(question_groups, list):
            raise ValidationError('question_groups必须为列表', self.name)

        #2.校验错题归属和必要字段，禁止覆盖其他用户的数据
        entry_ids = set()
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValidationError('错题必须为字典', self.name)
            for field in ('id', 'notebook_id', 'user_id'):
                if not isinstance(entry.get(field), str) or not entry[field].strip():
                    raise ValidationError(f'错题缺少有效的{field}', self.name)
            if entry['user_id'] != user_id:
                raise ValidationError('错题不属于当前用户', self.name)
            if entry['id'] in entry_ids:
                raise ValidationError('entries中存在重复错题ID', self.name)
            entry_ids.add(entry['id'])

        #3.校验题组及公共材料，不允许题组跨错题本引用
        group_map = {}
        for group in question_groups:
            if not isinstance(group, dict) or not isinstance(group.get('id'), str):
                raise ValidationError('题组缺少有效的id', self.name)
            if not group['id'].strip() or group['id'] in group_map:
                raise ValidationError('题组ID为空或者重复', self.name)
            if group.get('user_id', user_id) != user_id:
                raise ValidationError('题组不属于当前用户', self.name)
            group_map[group['id']] = group
        for entry in entries:
            group_id = entry.get('group_id')
            if group_id:
                if not isinstance(group_id, str):
                    raise ValidationError('group_id必须为字符串', self.name)
                group = group_map.get(group_id)
                if not group or group.get('notebook_id') != entry['notebook_id']:
                    raise ValidationError('题组不存在或者与错题不属于同一错题本', self.name)

        #4.更新并返回state
        state['source_type'] = 'wrong_entry'
        return state
