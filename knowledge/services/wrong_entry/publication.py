"""Coordinate durable reservations, immutable projections, verification, and atomic visibility."""
from collections import defaultdict

from knowledge.schema.wrong_entry_semantic import STRATEGY_VERSION
from knowledge.services.wrong_entry.config import SemanticConfig
from knowledge.services.wrong_entry.embedding import HybridEmbedder
from knowledge.services.wrong_entry.normalize import normalize_entries
from knowledge.services.wrong_entry.structure_extractor import StructureExtractor
from knowledge.services.wrong_entry.token_guard import TokenGuard
from knowledge.services.wrong_entry.view_builder import build_views


class PublicationService:
    def __init__(self, manifest, vector_repo=None, graph_repo=None, embedder=None, config=None, extractor=None):
        self.config = config or SemanticConfig.from_env()
        self.manifest, self.vector_repo, self.graph_repo = manifest, vector_repo, graph_repo
        self.embedder = embedder or HybridEmbedder(self.config.token_limit)
        self.extractor = extractor or StructureExtractor(use_llm=self.config.use_llm)

    def reserve(self, tenant_id, kb_id, entries, groups):
        snapshots = normalize_entries(tenant_id, kb_id, entries, groups)
        by_book = defaultdict(list)
        for snapshot in snapshots:
            by_book[snapshot.notebook_id].append(snapshot)
        jobs = []
        pipeline_version = f'{STRATEGY_VERSION}:{self.embedder.version}:llm={self.config.use_llm}'
        for questions in by_book.values():
            job = self.manifest.begin(questions, pipeline_version)
            if not self.manifest.is_ready(job):
                for item in job.items:
                    item.snapshot.structure = self.extractor.extract(item.snapshot)
            jobs.append(job)
        return jobs

    def prepare(self, job):
        self.manifest.assert_current(job)
        if self.manifest.is_ready(job):
            return []
        guard = TokenGuard(self.embedder.tokenizer, self.config.token_limit)
        views = [view for item in job.items for view in guard.prepare(item.snapshot, build_views(item.snapshot),
            item.generation, item.source_revision, self.embedder.version)]
        job.expected_view_ids = {item.generation: [v.index_item_id for v in views if v.generation == item.generation]
                                 for item in job.items}
        return views

    def publish(self, job, embedded):
        self.manifest.assert_current(job)
        if self.manifest.is_ready(job):
            import json
            from knowledge.schema.wrong_entry_semantic import AuthorizedScope
            rows = self.manifest.active(AuthorizedScope(tenant_id=job.tenant_id, kb_ids=[job.kb_id], notebook_ids=[job.notebook_id]))
            generations = {x.generation for x in job.items}
            count = sum(len(json.loads(r['view_ids'] or '[]')) for r in rows if r['active_generation'] in generations)
            return {'status': 'ready', 'reused': True, 'question_count': len(job.items), 'view_count': count}
        if self.vector_repo is None or self.graph_repo is None:
            raise ValueError('Both Milvus and Neo4j adapters are required for publication')
        # Two callers may reserve the same retry. Only one may mutate this generation.
        # A new reservation made while a writer is stuck gets a NEW epoch/generation.
        self.manifest.claim(job)
        try:
            expected_generations = {x.generation for x in job.items}
            actual_generations = {x.view.generation for x in embedded}
            if actual_generations != expected_generations:
                raise ValueError('Incomplete or foreign question embeddings')
            expected_ids = {ident for ids in job.expected_view_ids.values() for ident in ids}
            actual_ids = {x.view.index_item_id for x in embedded}
            if not expected_ids or actual_ids != expected_ids or len(actual_ids) != len(embedded):
                raise ValueError('The encoded views do not match the complete prepared-view manifest')
            for item in job.items:
                kinds = {v.view.view_type for v in embedded if v.view.generation == item.generation}
                if not {'stem', 'structure'} <= kinds:
                    raise ValueError('Missing required stem/structure views')
                if any(v.view.generation == item.generation and (v.view.tenant_id != job.tenant_id
                        or v.view.question_key != item.snapshot.question_key
                        or v.view.kb_id != item.snapshot.kb_id or v.view.notebook_id != item.snapshot.notebook_id
                        or v.view.entry_id != item.snapshot.entry_id or v.view.source_revision != item.source_revision
                        or v.view.embedding_version != self.embedder.version
                        or v.view.token_count > v.view.encoding_limit or v.view.encoding_limit != self.config.token_limit
                        or v.view.truncation_detected) for v in embedded):
                    raise ValueError('Invalid view ownership or token coverage')
            self.vector_repo.upsert(embedded)
            self.manifest.assert_current(job)
            self.graph_repo.upsert(job, [x.view for x in embedded])
            self.vector_repo.verify(embedded)
            self.graph_repo.verify(job, [x.view for x in embedded])
            by_generation = defaultdict(list)
            for item in embedded:
                by_generation[item.view.generation].append(item.view.index_item_id)
            self.manifest.activate(job, by_generation)
            return {'status': 'ready', 'reused': False, 'question_count': len(job.items), 'view_count': len(embedded)}
        except Exception as exc:
            self.manifest.fail(job, exc, writing=True)
            raise


def manifest_repository():
    from knowledge.repositories.wrong_entry_manifest import ManifestRepository
    return ManifestRepository(SemanticConfig.from_env().manifest_path)


def publication_service(*, storage=False):
    config = SemanticConfig.from_env()
    manifest = manifest_repository()
    if not storage:
        return PublicationService(manifest, config=config)
    from knowledge.repositories.wrong_entry_milvus import MilvusViewRepository
    from knowledge.repositories.wrong_entry_neo4j import Neo4jQuestionRepository
    from knowledge.utils.milvus_util import get_milvus_client
    from knowledge.utils.neo4j_util import get_neo4j_driver
    import os
    return PublicationService(manifest,
        vector_repo=MilvusViewRepository(get_milvus_client(), config.collection),
        graph_repo=Neo4jQuestionRepository(get_neo4j_driver(), os.getenv('NEO4J_DATABASE', 'neo4j')), config=config)
