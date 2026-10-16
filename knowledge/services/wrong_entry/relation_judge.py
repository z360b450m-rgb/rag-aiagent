"""Typed evidence-based findings. A rank score is never converted into confidence."""
import re

from knowledge.schema.wrong_entry_semantic import RelationFinding


def _negative(question):
    return bool(re.search(r'不正确|不能|不符合|不属于|错误的是|无法', question.stem))


class RelationJudge:
    def compare(self, source, target, intent='related'):
        if source.tenant_id != target.tenant_id:
            raise ValueError('Cross-tenant comparison is forbidden')
        findings = []

        def add(kind, status, similarities, differences=()):
            findings.append(RelationFinding(source_question_key=source.question_key,
                target_question_key=target.question_key, relation_kind=kind, status=status,
                similarities=list(similarities), differences=list(differences),
                evidence=source.structure.evidence + target.structure.evidence,
                source_hash=source.content_hash, target_hash=target.content_hash))

        if (source.material and target.material and source.material.material_key == target.material.material_key
                and source.material.content_hash == target.material.content_hash):
            add('SHARES_MATERIAL', 'confirmed', ['使用同一版本公共材料'])
        if target.entry_id in source.user_links:
            add('USER_LINK', 'confirmed', ['原题包含到该题的用户链接'])
        a, b = source.structure, target.structure
        differences = []
        for field, label in [('family', '任务类型'), ('action', '认知动作'), ('time_relation', '时间关系'),
                             ('quantity_roles', '量的角色'), ('prerequisite_steps', '必要子任务')]:
            if getattr(a, field) != getattr(b, field):
                differences.append(label + '不同')
        if a.constraints != b.constraints:
            differences.append('阈值、比较或量词约束需逐项核对')
        visual = a.representation == 'visual_unverified' or b.representation == 'visual_unverified'
        if visual:
            differences.append('必要图片尚未核实')
        if _negative(source) != _negative(target):
            add('CONTRASTS_WITH', 'candidate', ['题目可能形成肯定/否定对照'], ['否定要求不同'])
            if a.family == b.family and a.family != 'unknown':
                add('SAME_TYPE', 'rejected', [], ['否定要求不同，不能按同型直接迁移'])
        elif a.family != 'unknown' and a.family == b.family:
            shared = ['共享任务类型候选：' + a.family]
            if not any(x in differences for x in ('认知动作不同', '时间关系不同', '量的角色不同', '必要子任务不同')):
                add('SAME_TYPE', 'uncertain' if visual else 'candidate', shared, differences)
            else:
                add('METHOD_TRANSFER', 'candidate', shared, differences)
        elif a.family != 'unknown' and a.family.split('_')[0] == b.family.split('_')[0]:
            add('METHOD_TRANSFER', 'candidate', ['可能共享局部数量关系'], differences)
        shared_knowledge = sorted(set(a.knowledge) & set(b.knowledge))
        if shared_knowledge:
            add('SHARES_KNOWLEDGE', 'candidate', shared_knowledge, ['知识声明尚未审核'])
        if (source.stem == target.stem and source.options == target.options
                and source.asset_refs == target.asset_refs
                and (source.material.content_hash if source.material else '') == (target.material.content_hash if target.material else '')):
            add('DUPLICATE_CANDIDATE', 'candidate', ['题干、选项和资产引用一致'], ['仍需验证资产内容及选项映射'])
        if intent == 'same_error' and source.observed_answer and target.observed_answer:
            add('SAME_ERROR', 'uncertain', ['双方有导入作答记录'], ['尚无步骤级错因诊断，不能确认同错因'])
        return findings
