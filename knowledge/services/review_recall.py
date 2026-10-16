"""复用已发布题级索引召回复习候选；正文与权限仍以业务后端为准。"""
import logging

from fastapi import HTTPException

from knowledge.schema.wrong_entry_semantic import AuthorizedScope
from knowledge.services.wrong_entry.publication import manifest_repository
from knowledge.services.wrong_entry.runtime import retrieval_service
from knowledge.utils.milvus_util import get_milvus_client

logger = logging.getLogger(__name__)


def recall_reason(candidate):
    findings = [item for item in candidate.findings if item.status != 'rejected']
    parts = []
    if any(item.relation_kind == 'SHARES_MATERIAL' for item in findings):
        parts.append('与原题使用同一版本公共材料')
    if any(item.relation_kind in ('SAME_TYPE', 'METHOD_TRANSFER') for item in findings):
        family = {'share':'比重/占比','growth_rate':'增长率','ratio':'比值','average':'平均数',
                  'increment':'增长量'}.get(candidate.question.structure.family, '数量关系')
        parts.append(f'共享{family}任务结构')
    if not parts:
        labels = {'stem':'题意相似','structure':'解题结构相似','graph':'知识或材料关系命中'}
        parts = [labels[channel] for channel in candidate.channels if channel in labels]
    differences = list(dict.fromkeys(text for item in findings for text in item.differences))
    reason = '召回依据：'+'；'.join(parts or ['相似题目候选'])
    if differences:
        reason += '。需核对：'+'、'.join(differences[:2])
    return (reason+'（召回线索，知识点关联待核验）')[:200]


def semantic_recall(owner, anchor):
    scope = AuthorizedScope(tenant_id=owner, notebook_ids=[anchor['notebook_id']])
    diagnostics = {'strategy': 'semantic-v2', 'status': 'no_index', 'candidate_count': 0,
                   'hydrated_count': 0, 'channels': [], 'graph_available': False, 'warnings': []}
    try:
        manifest = manifest_repository()
        active = manifest.active(scope)
        if not active:
            diagnostics['warnings'].append('当前错题本没有已发布语义索引，使用同本候选补充。')
            return [], diagnostics, {}
        client = get_milvus_client()
        if client is None:
            raise RuntimeError('Milvus unavailable')
        result = retrieval_service(manifest, client, result_limit=49).search(
            scope, anchor['question'], anchor['id'], 'related', persist_findings=False)
        current = {row['active_generation'] for row in manifest.active(scope)}
        ids, channels, reasons = [], [], {}
        for candidate in result.candidates:
            question = candidate.question
            if (candidate.generation in current and question.entry_id != anchor['id'] and
                    scope.permits(question.tenant_id, question.kb_id, question.notebook_id)):
                ids.append(question.entry_id)
                channels.extend(candidate.channels)
                reasons[question.entry_id] = recall_reason(candidate)
        has_source = any(row['snapshot'].entry_id == anchor['id'] for row in active)
        diagnostics.update(status='complete' if result.graph_available and has_source else 'partial',
                           candidate_count=len(set(ids)), channels=list(dict.fromkeys(channels)),
                           graph_available=result.graph_available and has_source, warnings=list(result.warnings))
        if not has_source:
            diagnostics['warnings'].append('原题尚无已发布索引，本次仅以题干做向量召回，未扩展图关系。')
        logger.info('复习语义召回 entry=%s status=%s candidates=%s channels=%s graph_available=%s',
                    anchor['id'], diagnostics['status'], diagnostics['candidate_count'],
                    diagnostics['channels'], diagnostics['graph_available'])
        return list(dict.fromkeys(ids))[:49], diagnostics, reasons
    except Exception:
        logger.exception('关联复习语义召回未完成')
        diagnostics.update(status='unavailable', warnings=['Milvus/Neo4j 语义召回未完成，使用同本候选补充。'])
        return [], diagnostics, {}


def hydrate_recalled(read, anchor, entry_ids):
    """按召回顺序回读真实题目；失效索引的404仅剔除该候选，不放宽范围。"""
    def batch(ids):
        filters = {'notebook_ids': [anchor['notebook_id']], 'entry_ids': ids,
                   'knowledge_point': '', 'subject': '', 'scope': 'all', 'limit': len(ids)}
        try:
            data = read('/api/review-agent/review-candidates', filters)
        except HTTPException as exc:
            if exc.status_code != 404:
                raise
            if len(ids) == 1:
                return []
            middle = len(ids)//2
            return batch(ids[:middle]) + batch(ids[middle:])
        by_id = {row['id']: row for row in data['items']}
        if (data['filters'] != filters or set(by_id) != set(ids) or
                any(row['notebook_id'] != anchor['notebook_id'] for row in data['items'])):
            raise ValueError('语义候选回读范围不一致')
        return [by_id[ident] for ident in ids]

    result = []
    for start in range(0, len(entry_ids), 20):
        result.extend(batch(entry_ids[start:start+20]))
    return result
