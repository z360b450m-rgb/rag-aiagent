"""Build semantically separate drafts. Reference answers never leak into stem/structure views."""
import re

from knowledge.schema.wrong_entry_semantic import ViewDraft, stable_key
from knowledge.services.wrong_entry.evidence_binder import bind_evidence, evidence_for, material_evidence
from knowledge.services.wrong_entry.structure_extractor import structure_text


def build_views(question):
    refs = bind_evidence(question)
    visual = bool(question.asset_refs or (question.material and question.material.asset_refs))
    status = 'partial' if visual or question.material else 'sufficient'
    # Material is a separate evidence channel; copying the whole passage would dominate this vector.
    stem = '题干：\n' + question.stem
    if question.options:
        stem += '\n选项：\n' + '\n'.join(question.options)
    if question.material:
        stem += '\n本题依赖独立公共材料，材料完整性需回取核对。'
    views = [ViewDraft(owner_kind='question', owner_key=question.question_key, view_type='stem', content=stem,
                       evidence=refs[:1 + len(question.options)], coverage_status=status),
             ViewDraft(owner_kind='question', owner_key=question.question_key, view_type='structure',
                       content=structure_text(question.structure), evidence=question.structure.evidence,
                       coverage_status=question.structure.status)]
    # Reference text is a source claim, not automatically a correct method or verified knowledge label.
    reference = question.reference_text
    if reference and re.search(r'解析|方法|步骤|第一步|根据.*公式', reference):
        method = re.sub(r'^\s*[A-H][.．、。]?\s*(?:\n|$)', '', reference)
        method = re.sub(r'故本题选[^。\n]*[。]?', '', method).strip()
        if method:
            views.append(ViewDraft(owner_kind='question', owner_key=question.question_key, view_type='method',
                content='参考解析中的方法声明（尚未审核）：\n' + method,
                evidence=[evidence_for(question, 'reference_text', reference)], coverage_status='partial'))
    for ref in material_evidence(question):
        views.append(ViewDraft(owner_kind='material', owner_key=question.material.material_key,
            view_type='material_evidence', content=ref.quote, facet_id=ref.evidence_id,
            evidence=[ref], coverage_status=ref.status))
    if question.observed_answer:
        views.append(ViewDraft(owner_kind='attempt', owner_key=stable_key(question.question_key, question.observed_answer),
            view_type='error_observation', content='导入的个人作答记录（未诊断错因）：\n' + question.observed_answer,
            evidence=[evidence_for(question, 'observed_answer', question.observed_answer)], coverage_status='partial'))
    return views
