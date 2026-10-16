"""Runtime dependencies are assembled lazily; importing schemas never opens storage."""
import os
from dataclasses import replace

from knowledge.repositories.wrong_entry_milvus import MilvusViewRepository
from knowledge.repositories.wrong_entry_neo4j import Neo4jQuestionRepository
from knowledge.services.wrong_entry.config import SemanticConfig
from knowledge.services.wrong_entry.embedding import HybridEmbedder
from knowledge.services.wrong_entry.publication import manifest_repository
from knowledge.services.wrong_entry.retrieval import RetrievalService


def retrieval_service(manifest, milvus_client, *, result_limit=None):
    config = SemanticConfig.from_env()
    if result_limit is not None:
        config = replace(config, result_limit=result_limit)
    return RetrievalService(manifest, MilvusViewRepository(milvus_client, config.collection),
                            HybridEmbedder(config.token_limit), graph_repo=_LazyGraph(), config=config)


class _LazyGraph:
    def _repository(self):
        from knowledge.utils.neo4j_util import get_neo4j_driver
        return Neo4jQuestionRepository(get_neo4j_driver(), os.getenv('NEO4J_DATABASE', 'neo4j'))

    def candidates(self, *args):
        return self._repository().candidates(*args)

    def save_findings(self, *args):
        return self._repository().save_findings(*args)


def delete_index(tenant_id, kb_id, notebook_id=None, entry_id=None, *, manifest=None):
    """Revoke first. Failed physical cleanup never restores visibility."""
    from knowledge.schema.wrong_entry_semantic import AuthorizedScope
    config = SemanticConfig.from_env()
    manifest = manifest or manifest_repository()
    scope = AuthorizedScope(tenant_id=tenant_id, kb_ids=[kb_id],
                            notebook_ids=[notebook_id] if notebook_id is not None else [])
    existing = manifest.managed(scope)
    if entry_id is None:
        manifest.revoke_library(tenant_id, kb_id)
    else:
        manifest.delete(tenant_id, kb_id, notebook_id, entry_id)
    if not any(r['semantic_managed'] for r in existing):
        return
    from knowledge.utils.milvus_util import get_milvus_client
    from knowledge.utils.neo4j_util import get_neo4j_driver
    MilvusViewRepository(get_milvus_client(), config.collection).delete(tenant_id, kb_id, notebook_id, entry_id)
    Neo4jQuestionRepository(get_neo4j_driver(), os.getenv('NEO4J_DATABASE', 'neo4j')).delete(
        tenant_id, kb_id, notebook_id, entry_id)


def candidate_document(candidate, intent):
    q = candidate.question
    content = '题干：\n' + q.stem + ('\n选项：\n' + '\n'.join(q.options) if q.options else '')
    if q.material:
        content += '\n公共材料：\n' + q.material.text
    if q.asset_refs or (q.material and q.material.asset_refs):
        content += '\n题目含图片；本次文字检索未核实视觉内容，请打开原题核对。'
    if intent == 'explain' and q.reference_text:
        content += '\n原题参考答案/解析（来源尚未审核）：\n' + q.reference_text
    if candidate.findings:
        content += '\n关系证据：\n' + '\n'.join(
            f'{f.relation_kind} [{f.status}]：' + '；'.join(f.similarities + f.differences)
            for f in candidate.findings)
    return {'question_key': q.question_key, 'entry_id': q.entry_id, 'notebook_id': q.notebook_id,
            'kb_id': q.kb_id, 'title': q.title, 'content': content, 'source_type': 'wrong_entry',
            'source': 'personal_semantic_index', 'generation': candidate.generation,
            'relation_findings': [f.model_dump() for f in candidate.findings]}
