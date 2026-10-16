"""复习入口复用实际检索服务，存储/编码适配器隔离，发布清单使用真实SQLite。"""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from fastapi import HTTPException

from knowledge.repositories.wrong_entry_manifest import ManifestRepository
from knowledge.services import review_recall as module
from knowledge.services.wrong_entry.config import SemanticConfig
from knowledge.services.wrong_entry.publication import PublicationService
from knowledge.services.wrong_entry.retrieval import RetrievalService
from knowledge.test.test_wrong_entry_semantic import FakeEmbedder, MemoryVectorRepository, MemoryGraphRepository


class RecallTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.manifest = ManifestRepository(Path(temp.name)/'manifest.sqlite3')
        self.config = SemanticConfig(collection='test', manifest_path=self.manifest.path, token_limit=256)
        self.vector, self.graph, self.embedder = MemoryVectorRepository(), MemoryGraphRepository(), FakeEmbedder()
        publisher = PublicationService(self.manifest,self.vector,self.graph,self.embedder,self.config)
        entries = [dict(id=ident,user_id='alice',notebook_id='book',question='求甲地区占总量的比重。',
                        title=ident,tags=['比重'],updated_at=1) for ident in ('anchor','a','b','c')]
        for job in publisher.reserve('alice','library',entries,[]):
            publisher.publish(job,self.embedder.encode_views(publisher.prepare(job)))
        self.anchor = {'id':'anchor','notebook_id':'book','question':'求甲地区占总量的比重。'}
        self.graph.save_findings = MagicMock()
        self.graph.candidates = MagicMock(return_value=[{
            'generation':row['active_generation']} for row in self.manifest.active(
                module.AuthorizedScope(tenant_id='alice')) if row['entry_id']!='anchor'])
        def service(manifest, client, *, result_limit):
            return RetrievalService(manifest,self.vector,self.embedder,self.graph,replace(self.config,result_limit=result_limit))
        for name,value in [('manifest_repository',self.manifest),('get_milvus_client',object())]:
            patcher=patch.object(module,name,return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher=patch.object(module,'retrieval_service',side_effect=service)
        self.factory=patcher.start()
        self.addCleanup(patcher.stop)

    def test_existing_vector_and_graph_routes_fuse_without_persisting_findings(self):
        ids,info,reasons=module.semantic_recall('alice',self.anchor)
        self.assertEqual(set(ids),{'a','b','c'})
        self.assertEqual(set(info['channels']),{'stem','structure','graph'})
        self.assertEqual(info['status'],'complete')
        self.assertEqual(info['candidate_count'],3)
        self.assertEqual(set(reasons),set(ids))
        self.assertTrue(all('比重/占比' in reason for reason in reasons.values()))
        self.assertTrue(info['graph_available'])
        self.assertTrue(self.vector.calls)
        self.graph.candidates.assert_called_once()
        self.graph.save_findings.assert_not_called()
        self.assertEqual(self.factory.call_args.kwargs['result_limit'],49)
        self.assertTrue(all(call[0].tenant_id=='alice' and call[0].notebook_ids==['book'] for call in self.vector.calls))

    def test_missing_index_and_other_owner_never_query_remote_stores(self):
        for owner,anchor in [('bob',self.anchor),('alice',{**self.anchor,'notebook_id':'other'})]:
            ids,info,_=module.semantic_recall(owner,anchor)
            self.assertEqual(ids,[])
            self.assertEqual(info['status'],'no_index')
        self.factory.assert_not_called()

    def test_graph_failure_keeps_vector_candidates_and_reports_degradation(self):
        self.graph.candidates.side_effect=RuntimeError('offline')
        ids,info,_=module.semantic_recall('alice',self.anchor)
        self.assertEqual(len(ids),3)
        self.assertEqual(info['status'],'partial')
        self.assertFalse(info['graph_available'])
        self.assertTrue(info['warnings'])

    def test_vector_failure_is_reported_and_not_disguised_as_semantic_success(self):
        self.factory.side_effect=RuntimeError('offline')
        with self.assertLogs(module.logger,level='ERROR'):
            ids,info,_=module.semantic_recall('alice',self.anchor)
        self.assertEqual(ids,[])
        self.assertEqual(info['status'],'unavailable')

    def test_unindexed_anchor_uses_question_query_and_reports_vector_only(self):
        ids,info,_=module.semantic_recall('alice',{**self.anchor,'id':'new'})
        self.assertEqual(len(ids),4)
        self.assertEqual(info['status'],'partial')
        self.assertFalse(info['graph_available'])
        self.graph.candidates.assert_not_called()

    def test_hydration_batches_preserves_rank_and_skips_deleted_or_moved_entries(self):
        ids=[str(index) for index in range(45)]
        def read(path,filters):
            self.assertLessEqual(len(filters['entry_ids']),20)
            self.assertEqual(filters['notebook_ids'],['book'])
            if '7' in filters['entry_ids']:
                raise HTTPException(404,'not available')
            return {'filters':filters,'items':[{'id':ident,'notebook_id':'book'}
                for ident in reversed(filters['entry_ids'])]}
        rows=module.hydrate_recalled(read,self.anchor,ids)
        self.assertEqual([row['id'] for row in rows],[ident for ident in ids if ident!='7'])

    def test_hydration_does_not_accept_foreign_notebook_or_hide_login_failures(self):
        def foreign(path,filters):
            return {'filters':filters,'items':[{'id':'a','notebook_id':'foreign'}]}
        with self.assertRaises(ValueError):
            module.hydrate_recalled(foreign,self.anchor,['a'])
        def expired(path,filters):
            raise HTTPException(401,'expired')
        with self.assertRaises(HTTPException) as raised:
            module.hydrate_recalled(expired,self.anchor,['a'])
        self.assertEqual(raised.exception.status_code,401)
