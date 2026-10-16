"""Evidence references preserve source fields; selection never implies complete coverage."""
import re
from knowledge.schema.wrong_entry_semantic import EvidenceRef, stable_key


def evidence_for(question, field, quote, *, material=False):
    owner = question.material.material_key if material else question.question_key
    digest = question.material.content_hash if material else question.content_hash
    return EvidenceRef(evidence_id=stable_key(owner, digest, field, quote), owner_key=owner,
                       source_hash=digest, field=field, quote=quote,
                       status='partial' if material and question.material.asset_refs else 'sufficient')


def material_evidence(question):
    if not question.material:
        return []
    paragraphs = []
    for block in re.split(r'(\[表格开始\][\s\S]*?\[表格结束\])', question.material.text):
        if block.startswith('[表格开始]'):
            paragraphs.append(block)
        else:
            paragraphs.extend(p.strip() for p in re.split(r'\n\s*\n', block) if p.strip())
    return [evidence_for(question, f'material.paragraph.{i}', p, material=True)
            for i, p in enumerate(paragraphs)]


def bind_evidence(question):
    """Whole material remains accessible. This baseline deliberately does not claim minimal sufficiency."""
    refs = [evidence_for(question, 'stem', question.stem)]
    refs.extend(evidence_for(question, f'options.{i}', option) for i, option in enumerate(question.options))
    refs.extend(material_evidence(question))
    return refs
