"""Typed contracts for the wrong-question semantic index (independent of graph state)."""
from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

STRATEGY_VERSION = 'wrong-entry-semantic-v2.1'
EvidenceStatus = Literal['sufficient', 'partial', 'unknown']
ViewType = Literal['stem', 'structure', 'method', 'material_evidence', 'error_observation']
RetrievalIntent = Literal['explain', 'same_type', 'transfer', 'related', 'siblings', 'same_error', 'duplicate']


def stable_key(*parts) -> str:
    encoded = json.dumps(parts, ensure_ascii=False, sort_keys=True, separators=(',', ':'), default=str)
    return hashlib.sha256(encoded.encode('utf-8')).hexdigest()


class Contract(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)


class AuthorizedScope(Contract):
    tenant_id: str = Field(min_length=1)
    kb_ids: list[str] = Field(default_factory=list)
    notebook_ids: list[str] = Field(default_factory=list)
    # Empty lists mean all of THIS verified tenant's permitted index, never all tenants.
    # HTTP callers must pass through the existing scope/ownership resolver first.

    def permits(self, tenant_id: str, kb_id: str, notebook_id: str) -> bool:
        return (tenant_id == self.tenant_id and (not self.kb_ids or kb_id in self.kb_ids)
                and (not self.notebook_ids or notebook_id in self.notebook_ids))


class EvidenceRef(Contract):
    evidence_id: str
    owner_key: str
    source_hash: str
    field: str
    quote: str
    status: EvidenceStatus = 'partial'


class MaterialSnapshot(Contract):
    material_key: str
    group_id: str
    text: str = ''
    asset_refs: list[str] = Field(default_factory=list)
    content_hash: str
    source_updated_at: int = 0
    visual_status: Literal['not_required', 'unverified'] = 'not_required'


class TaskStructure(Contract):
    family: str = 'unknown'
    goal: str = ''
    action: str = 'unknown'
    time_relation: str = 'unknown'
    quantity_roles: dict[str, str] = Field(default_factory=dict)
    constraints: list[str] = Field(default_factory=list)
    prerequisite_steps: list[str] = Field(default_factory=list)
    knowledge: list[str] = Field(default_factory=list)
    representation: str = 'text'
    evidence: list[EvidenceRef] = Field(default_factory=list)
    status: EvidenceStatus = 'partial'
    extractor_version: str = 'rules-v1'


class QuestionSnapshot(Contract):
    question_key: str
    tenant_id: str
    entry_id: str
    kb_id: str = ''
    notebook_id: str
    title: str = ''
    subject: str = ''
    stem: str
    options: list[str] = Field(default_factory=list)
    material: MaterialSnapshot | None = None
    asset_refs: list[str] = Field(default_factory=list)
    user_links: list[str] = Field(default_factory=list)
    reference_text: str = ''
    observed_answer: str = ''
    observation_source: str = 'imported_answer'
    question_kind: Literal['exercise', 'note', 'demo', 'unknown'] = 'unknown'
    tags: list[str] = Field(default_factory=list)
    source: str = ''
    source_updated_at: int = 0
    content_hash: str
    structure: TaskStructure = Field(default_factory=TaskStructure)

    @property
    def projection_key(self) -> str:
        return stable_key(self.tenant_id, self.kb_id, self.notebook_id, self.entry_id)


class ViewDraft(Contract):
    owner_kind: Literal['question', 'material', 'attempt']
    owner_key: str
    view_type: ViewType
    content: str
    facet_id: str = ''
    evidence: list[EvidenceRef] = Field(default_factory=list)
    coverage_status: EvidenceStatus = 'partial'


class SemanticView(ViewDraft):
    index_item_id: str
    question_key: str
    tenant_id: str
    kb_id: str
    notebook_id: str
    entry_id: str
    generation: str
    source_revision: int
    segment_no: int
    segment_count: int
    token_count: int
    encoding_limit: int
    embedding_version: str
    strategy_version: str = STRATEGY_VERSION
    truncation_detected: bool = False


class EmbeddedView(Contract):
    view: SemanticView
    dense_vector: list[float]
    sparse_vector: dict[int, float]


class RelationFinding(Contract):
    source_question_key: str
    target_question_key: str
    relation_kind: Literal['SAME_TYPE', 'METHOD_TRANSFER', 'SHARES_KNOWLEDGE', 'SHARES_MATERIAL',
                           'CONTRASTS_WITH', 'DUPLICATE_CANDIDATE', 'USER_LINK', 'SAME_ERROR']
    status: Literal['candidate', 'confirmed', 'uncertain', 'rejected']
    similarities: list[str] = Field(default_factory=list)
    differences: list[str] = Field(default_factory=list)
    evidence: list[EvidenceRef] = Field(default_factory=list)
    source_hash: str
    target_hash: str
    judge_version: str = 'evidence-rules-v1'


class PublicationItem(Contract):
    snapshot: QuestionSnapshot
    generation: str
    source_revision: int


class PublicationJob(Contract):
    job_id: str
    tenant_id: str
    kb_id: str
    notebook_id: str
    epoch: int
    items: list[PublicationItem]
    expected_view_ids: dict[str, list[str]] = Field(default_factory=dict)


class QuestionCandidate(Contract):
    question: QuestionSnapshot
    generation: str
    rank_score: float = 0.0
    channels: list[str] = Field(default_factory=list)
    findings: list[RelationFinding] = Field(default_factory=list)


class RetrievalResult(Contract):
    intent: RetrievalIntent
    candidates: list[QuestionCandidate] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    graph_available: bool = True
    exhausted: bool = False
