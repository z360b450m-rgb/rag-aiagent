"""Semantic indexing integration with real SQLite transactions and isolated storage/model adapters."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import ExitStack
from unittest.mock import MagicMock, patch
from types import SimpleNamespace

from knowledge.repositories.wrong_entry_manifest import ManifestRepository, SupersededPublication
from knowledge.repositories.wrong_entry_milvus import MilvusViewRepository
from knowledge.repositories.wrong_entry_neo4j import Neo4jQuestionRepository
from knowledge.schema.wrong_entry_semantic import AuthorizedScope, EvidenceRef, TaskStructure
from knowledge.services.wrong_entry.config import SemanticConfig
from knowledge.services.wrong_entry.normalize import normalize_entries
from knowledge.services.wrong_entry.publication import PublicationService
from knowledge.services.wrong_entry.relation_judge import RelationJudge
from knowledge.services.wrong_entry.retrieval import RetrievalService, infer_intent
from knowledge.services.wrong_entry.structure_extractor import StructureExtractor
from knowledge.services.wrong_entry.token_guard import TokenBudgetExceeded, TokenGuard
from knowledge.services.wrong_entry.view_builder import build_views
from knowledge.schema.wrong_entry_semantic import EmbeddedView


class CharacterTokenizer:
    def encode(self, text, **kwargs):
        return [1] + list(text) + [2]


class FakeEmbedder:
    tokenizer = CharacterTokenizer()
    version = 'fake-model-v1'

    def encode_texts(self, texts):
        return [([1.0, 0.5], {1: 1.0}) for _ in texts]

    def encode_views(self, views):
        return [EmbeddedView(view=v, dense_vector=d, sparse_vector=s)
                for v, (d, s) in zip(views, self.encode_texts([x.content for x in views]))]


class MemoryVectorRepository:
    def __init__(self):
        self.rows, self.calls = {}, []

    def upsert(self, embedded):
        for item in embedded:
            self.rows[item.view.index_item_id] = item.model_copy(deep=True)

    def verify(self, embedded):
        if any(x.view.index_item_id not in self.rows for x in embedded):
            raise RuntimeError('Missing vectors')

    def search(self, scope, generations, view_type, dense, sparse, embedding_version, limit=200):
        self.calls.append((scope, list(generations), view_type))
        rows = [x for x in self.rows.values() if x.view.generation in generations
                and x.view.view_type == view_type and x.view.embedding_version == embedding_version
                and scope.permits(x.view.tenant_id, x.view.kb_id, x.view.notebook_id)]
        return [{'entity': x.view.model_dump()} for x in rows[:limit]]


class MemoryGraphRepository:
    def __init__(self):
        self.generations, self.findings = set(), []

    def upsert(self, job, views):
        self.generations.update(x.generation for x in job.items)

    def verify(self, job, views):
        if any(x.generation not in self.generations for x in job.items):
            raise RuntimeError('Missing graph')

    def candidates(self, scope, source_generation, allowed_generations, limit=100):
        return []

    def save_findings(self, source, target, findings):
        self.findings.extend(findings)


class SemanticTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.manifest = ManifestRepository(Path(self.temp.name) / 'manifest.sqlite3')
        self.config = SemanticConfig(collection='test_semantic', manifest_path=self.manifest.path, token_limit=256)
        self.vector, self.graph, self.embedder = MemoryVectorRepository(), MemoryGraphRepository(), FakeEmbedder()
        self.service = PublicationService(self.manifest, self.vector, self.graph, self.embedder, self.config)
        self.scope = AuthorizedScope(tenant_id='alice', kb_ids=['library'], notebook_ids=['book'])

    @staticmethod
    def entry(ident='q1', text='2020年甲地区面积是乙地区的多少倍？', **kwargs):
        return {'id': ident, 'user_id': 'alice', 'notebook_id': 'book', 'question': text,
                'title': ident, 'subject': '资料分析', 'updated_at': 100, **kwargs}

    def snapshots(self, entries=None, groups=None):
        return normalize_entries('alice', 'library', entries or [self.entry()], groups or [])

    def publish(self, entries=None, groups=None):
        jobs = self.service.reserve('alice', 'library', entries or [self.entry()], groups or [])
        for job in jobs:
            embedded = self.embedder.encode_views(self.service.prepare(job))
            self.service.publish(job, embedded)
        return jobs

    def test_answer_and_signed_image_url_are_not_in_stem_or_structure(self):
        entry = self.entry(question_kind='exercise',
            text='<p>求比值。</p><img src="https://host/image?token=SECRET" alt="题图">',
            correct_answer='B\n解析：第一步计算两者的比值，故本题选B。', wrong_answer='A')
        original = copy.deepcopy(entry)
        q = self.snapshots([entry])[0]
        q.structure = StructureExtractor().extract(q)
        views = build_views(q)
        core = '\n'.join(x.content for x in views if x.view_type in ('stem', 'structure'))
        self.assertNotIn('SECRET', core)
        self.assertNotIn('第一步', core)
        self.assertNotIn('学生错误答案', core)
        self.assertIn('https://host/image?token=SECRET', q.asset_refs)
        self.assertEqual(entry, original)
        self.assertEqual(next(x for x in views if x.view_type == 'error_observation').coverage_status, 'partial')

    def test_material_is_independent_of_task_view(self):
        group = {'id': 'g', 'notebook_id': 'book', 'material': '葡萄种植材料。' * 50}
        q = self.snapshots([self.entry(group_id='g')], [group])[0]
        views = build_views(q)
        self.assertNotIn('葡萄种植', next(x.content for x in views if x.view_type == 'stem'))
        self.assertTrue(any(x.owner_kind == 'material' and '葡萄种植' in x.content for x in views))

    def test_token_segments_cover_the_complete_input_without_truncation(self):
        q = self.snapshots([self.entry(text='请计算两地区面积比值。' * 30)])[0]
        q.structure = StructureExtractor().extract(q)
        draft = build_views(q)[0]
        views = TokenGuard(self.embedder.tokenizer, 100).prepare(q, [draft], 'g', 1, 'v')
        self.assertGreater(len(views), 1)
        recovered = ''.join(v.content.split('\n', 1)[1] for v in views)
        self.assertEqual(recovered, draft.content)
        self.assertTrue(all(v.token_count <= 100 and not v.truncation_detected for v in views))

    def test_indivisible_option_over_budget_fails_instead_of_silently_truncating(self):
        q = self.snapshots([self.entry(text='选择正确项。\nA. ' + '长' * 300)])[0]
        with self.assertRaises(TokenBudgetExceeded):
            TokenGuard(self.embedder.tokenizer, 100).prepare(q, build_views(q), 'g', 1, 'v')

    def test_multiline_formula_remains_one_atom(self):
        text = '题干。\n$$a+b;\nc+d$$\n下一句。'
        atoms = list(TokenGuard(self.embedder.tokenizer)._atoms(text))
        self.assertIn('$$a+b;\nc+d$$', atoms)
        self.assertEqual(''.join(atoms), text)

    def test_html_table_is_not_split_from_its_header(self):
        q = self.snapshots([self.entry(text='<p>判断各年产量。</p><table><tr><th>年份</th><th>万吨</th></tr>'
                                           '<tr><td>2020</td><td>100</td></tr></table>')])[0]
        atoms = list(TokenGuard(self.embedder.tokenizer)._atoms(q.stem))
        table = next(x for x in atoms if x.startswith('[表格开始]'))
        self.assertIn('万吨', table)
        self.assertIn('100', table)

    def test_material_paragraph_binding_keeps_table_with_header(self):
        group = {'id': 'g', 'notebook_id': 'book', 'material':
                 '<table><tr><th>年份</th><th>万元</th></tr><tr><td>2020</td><td>100</td></tr></table>'}
        q = self.snapshots([self.entry(group_id='g')], [group])[0]
        evidence = [x for x in build_views(q) if x.view_type == 'material_evidence']
        self.assertEqual(len(evidence), 1)
        self.assertIn('万元', evidence[0].content)
        self.assertIn('100', evidence[0].content)

    def test_option_and_multiline_formula_cannot_be_separated(self):
        text = '题干。\nA. 公式 $$a+b;\nc+d$$\nB. 另一选项。'
        atoms = list(TokenGuard(self.embedder.tokenizer)._atoms(text))
        option = next(x for x in atoms if x.startswith('A.'))
        self.assertIn('$$a+b;\nc+d$$', option)
        self.assertEqual(''.join(atoms), text)

    def test_missing_and_foreign_material_are_rejected(self):
        for groups in ([], [{'id': 'g', 'notebook_id': 'foreign', 'material': 'x'}]):
            with self.assertRaises(ValueError):
                self.snapshots([self.entry(group_id='g')], groups)

    def test_multi_material_foreign_tenant_is_rejected(self):
        with self.assertRaises(ValueError):
            self.snapshots([self.entry(group_id='g')], [{'id': 'g', 'notebook_id': 'book', 'user_id': 'bob'}])

    def test_missing_answer_does_not_invent_method_or_error_views(self):
        types = {v.view_type for v in build_views(self.snapshots()[0])}
        self.assertEqual(types, {'stem', 'structure'})

    def test_no_single_store_success_is_visible(self):
        jobs = self.service.reserve('alice', 'library', [self.entry()], [])
        embedded = self.embedder.encode_views(self.service.prepare(jobs[0]))
        self.graph.upsert = MagicMock(side_effect=RuntimeError('graph down'))
        with self.assertRaises(RuntimeError):
            self.service.publish(jobs[0], embedded)
        self.assertTrue(self.vector.rows)
        self.assertEqual(self.manifest.active(self.scope), [])
        retry = self.service.reserve('alice', 'library', [self.entry()], [])[0]
        self.assertEqual(retry.job_id, jobs[0].job_id)

    def test_failed_replacement_keeps_consistent_published_old_snapshot(self):
        old = self.publish()[0]
        replacement = self.service.reserve('alice', 'library', [self.entry(text='新问题。', updated_at=101)], [])[0]
        self.graph.verify = MagicMock(side_effect=RuntimeError('incomplete graph'))
        with self.assertRaises(RuntimeError):
            self.service.publish(replacement, self.embedder.encode_views(self.service.prepare(replacement)))
        visible = self.manifest.active(self.scope)
        self.assertEqual(visible[0]['active_generation'], old.items[0].generation)
        self.assertEqual(visible[0]['snapshot'].stem, self.entry()['question'])

    def test_successful_retry_reuses_ids_and_does_not_duplicate_published_questions(self):
        first = self.publish()[0]
        count = len(self.vector.rows)
        retry = self.publish()[0]
        self.assertEqual(first.job_id, retry.job_id)
        self.assertEqual(len(self.vector.rows), count)
        self.assertEqual(len(self.manifest.active(self.scope)), 1)
        self.assertTrue(self.service.publish(retry, [])['reused'])

    def test_late_old_worker_cannot_activate_after_new_reservation(self):
        old = self.service.reserve('alice', 'library', [self.entry()], [])[0]
        self.service.reserve('alice', 'library', [self.entry(text='新问题。', updated_at=101)], [])
        with self.assertRaises(SupersededPublication):
            self.manifest.activate(old, {old.items[0].generation: ['id']})
        self.assertEqual(self.manifest.active(self.scope), [])

    def test_duplicate_workers_cannot_write_the_same_generation_concurrently(self):
        job = self.service.reserve('alice', 'library', [self.entry()], [])[0]
        embedded = self.embedder.encode_views(self.service.prepare(job))
        original = self.vector.upsert
        attempts = []
        def upsert(rows):
            with self.assertRaises(SupersededPublication):
                self.service.publish(job, embedded)
            attempts.append(True)
            original(rows)
        self.vector.upsert = upsert
        self.service.publish(job, embedded)
        self.assertEqual(attempts, [True])
        self.assertTrue(self.manifest.is_ready(job))

    def test_retry_of_stuck_writer_gets_a_different_generation(self):
        old = self.service.reserve('alice', 'library', [self.entry()], [])[0]
        self.manifest.claim(old)
        replacement = self.service.reserve('alice', 'library', [self.entry()], [])[0]
        self.assertNotEqual(old.items[0].generation, replacement.items[0].generation)
        with self.assertRaises(SupersededPublication):
            self.manifest.assert_current(old)

    def test_stale_source_timestamp_is_rejected(self):
        self.publish([self.entry(updated_at=200)])
        with self.assertRaises(SupersededPublication):
            self.service.reserve('alice', 'library', [self.entry(text='旧快照。', updated_at=100)], [])

    def test_delete_invalidates_pending_worker_and_survives_repository_restart(self):
        job = self.service.reserve('alice', 'library', [self.entry()], [])[0]
        self.manifest.delete('alice', 'library', 'book', 'q1')
        restarted = ManifestRepository(self.manifest.path)
        with self.assertRaises(SupersededPublication):
            restarted.activate(job, {job.items[0].generation: ['id']})
        self.assertTrue(restarted.managed(self.scope)[0]['deleted'])
        self.assertEqual(restarted.active(self.scope), [])

    def test_library_revocation_blocks_even_new_book_reservations(self):
        self.manifest.revoke_library('alice', 'library')
        with self.assertRaises(SupersededPublication):
            self.service.reserve('alice', 'library', [self.entry(notebook_id='new-book')], [])

    def test_material_change_reprojects_all_existing_siblings_atomically(self):
        group = {'id': 'g', 'notebook_id': 'book', 'material': '单位：万元。'}
        entries = [self.entry('q1', group_id='g'), self.entry('q2', text='求现期量。', group_id='g')]
        self.publish(entries, [group])
        old = {r['entry_id']: r['active_generation'] for r in self.manifest.active(self.scope)}
        group['material'] = '单位：元。'
        jobs = self.service.reserve('alice', 'library', [entries[0]], [group])
        self.assertEqual({x.snapshot.entry_id for x in jobs[0].items}, {'q1', 'q2'})
        self.assertEqual({r['entry_id']: r['active_generation'] for r in self.manifest.active(self.scope)}, old)
        self.service.publish(jobs[0], self.embedder.encode_views(self.service.prepare(jobs[0])))
        visible = self.manifest.active(self.scope)
        self.assertEqual({r['snapshot'].material.text for r in visible}, {'单位：元。'})
        self.assertTrue(all(r['active_generation'] != old[r['entry_id']] for r in visible))

    def test_other_tenant_and_other_library_not_visible(self):
        self.publish()
        self.assertEqual(self.manifest.active(AuthorizedScope(tenant_id='bob')), [])
        self.assertEqual(self.manifest.active(AuthorizedScope(tenant_id='alice', kb_ids=['foreign'])), [])

    def test_known_stale_material_cannot_roll_back_all_siblings(self):
        entries = [self.entry('q1', group_id='g'), self.entry('q2', group_id='g')]
        old = {'id': 'g', 'notebook_id': 'book', 'material': '单位：万元。'}
        new = {**old, 'material': '单位：元。'}
        self.publish(entries, [old])
        self.publish([entries[0]], [new])
        with self.assertRaises(SupersededPublication):
            self.service.reserve('alice', 'library', [entries[1]], [old])
        self.assertEqual({r['snapshot'].material.text for r in self.manifest.active(self.scope)}, {'单位：元。'})

    def test_material_revert_with_explicit_new_source_version_is_allowed(self):
        entry = self.entry(group_id='g')
        group = {'id': 'g', 'notebook_id': 'book', 'material': '原材料。', 'updated_at': 100}
        self.publish([entry], [group])
        self.publish([entry], [{**group, 'material': '修订材料。', 'updated_at': 101}])
        self.publish([entry], [{**group, 'updated_at': 102}])
        self.assertEqual(self.manifest.active(self.scope)[0]['snapshot'].material.text, '原材料。')

    def test_wrong_scope_in_view_prevents_any_remote_write(self):
        job = self.service.reserve('alice', 'library', [self.entry()], [])[0]
        embedded = self.embedder.encode_views(self.service.prepare(job))
        embedded[0].view.kb_id = 'foreign'
        with self.assertRaises(ValueError):
            self.service.publish(job, embedded)
        self.assertFalse(self.vector.rows)
        self.assertFalse(self.manifest.active(self.scope))

    def test_missing_nonstem_view_cannot_be_published_as_complete(self):
        job = self.service.reserve('alice', 'library', [self.entry()], [])[0]
        views = self.service.prepare(job)
        embedded = self.embedder.encode_views([v for v in views if v.view_type == 'stem'])
        with self.assertRaises(ValueError):
            self.service.publish(job, embedded)
        self.assertFalse(self.vector.rows)
        self.assertFalse(self.manifest.active(self.scope))

    def test_complete_real_langgraph_path_publishes_both_projections(self):
        from knowledge.processor.import_process import main_graph
        modules = ['wrong_entry_semantic_node', 'wrong_entry_views_node', 'wrong_entry_embed_node', 'wrong_entry_publish_node']
        with ExitStack() as stack:
            for module in modules:
                stack.enter_context(patch(f'knowledge.processor.import_process.nodes.{module}.publication_service',
                                          return_value=self.service))
            result = main_graph.run_wrong_entry_graph('alice', [self.entry()], kb_id='library')
        self.assertEqual(result['publication_result']['status'], 'ready')
        self.assertTrue(result['publication_result']['view_count'])
        self.assertTrue(self.vector.rows)
        self.assertTrue(self.graph.generations)
        self.assertTrue(self.manifest.active(self.scope))

    def test_direct_question_lookup_does_not_require_legacy_encoder(self):
        from knowledge.processor.query_process.node import wrong_entry_search_node as node
        from knowledge.processor.query_process.state import create_default_state
        self.publish()
        retrieval = RetrievalService(self.manifest, self.vector, self.embedder, self.graph, self.config)
        client = MagicMock()
        client.has_collection.return_value = False
        with patch.object(node, 'manifest_repository', return_value=self.manifest), \
                patch.object(node, 'get_milvus_client', return_value=client), \
                patch.object(node, 'retrieval_service', return_value=retrieval), \
                patch.object(node, 'get_bge_m3_embedding_model', side_effect=AssertionError('unnecessary encoder')):
            state = node.WrongEntrySearchNode().process(create_default_state(
                original_query='讲解这题', user_id='alice', kb_ids=['library'], notebook_ids=['book'],
                current_question={'id': 'q1'}))
        self.assertTrue(state['semantic_retrieval'])
        self.assertEqual(state['reranked_docs'][0]['entry_id'], 'q1')

    def test_late_deletion_cannot_fall_back_to_old_chunk(self):
        from knowledge.processor.query_process.node.wrong_entry_search_node import WrongEntrySearchNode
        from knowledge.schema.wrong_entry_semantic import QuestionCandidate, RetrievalResult
        self.publish()
        active = self.manifest.active(self.scope)[0]
        result = RetrievalResult(intent='explain', candidates=[QuestionCandidate(
            question=active['snapshot'], generation=active['active_generation'])])
        self.manifest.delete('alice', 'library', 'book', 'q1')
        legacy = [{'entity': {'entry_id': 'q1', 'user_id': 'alice', 'kb_id': 'library', 'notebook_id': 'book', 'content': '旧数据'}}]
        state = WrongEntrySearchNode._finish({}, result, legacy, self.scope, self.manifest)
        self.assertEqual(state['reranked_docs'], [])

    def test_legacy_find_similar_excludes_source_and_embeds_real_source_task(self):
        from knowledge.processor.query_process.node import wrong_entry_search_node as node
        from knowledge.processor.query_process.state import create_default_state
        client = MagicMock()
        client.has_collection.return_value = True
        client.query.return_value = [{'content': '公共材料：很长的材料。\n题干：甲地面积是乙地多少倍？\n正确答案：B'}]
        with patch.object(node, 'manifest_repository', return_value=self.manifest), \
                patch.object(node, 'get_milvus_client', return_value=client), \
                patch.object(node, 'get_bge_m3_embedding_model', return_value=MagicMock()), \
                patch.object(node, 'generate_hybrid_embeddings', return_value={'dense': [[1]], 'sparse': [{1: 1}]}) as encode, \
                patch.object(node, 'create_hybrid_search_requests', return_value=[]) as requests, \
                patch.object(node, 'execute_hybrid_search_query', return_value=[[]]):
            node.WrongEntrySearchNode().process(create_default_state(original_query='找与这题类似的题',
                user_id='alice', current_question={'id': 'q1'}, kb_ids=['library']))
        self.assertIn('entry_id != "q1"', requests.call_args.kwargs['expr'])
        self.assertNotIn('entry_id == "q1"', requests.call_args.kwargs['expr'])
        self.assertIn('甲地面积', encode.call_args.kwargs['embedding_documents'][0])
        self.assertNotIn('正确答案', encode.call_args.kwargs['embedding_documents'][0])

    def test_lost_manifest_fails_closed_instead_of_resurrecting_legacy_data(self):
        from knowledge.processor.query_process.node import wrong_entry_search_node as node
        from knowledge.processor.query_process.state import create_default_state
        from knowledge.processor.query_process.exceptions import SearchError
        client = MagicMock()
        client.has_collection.return_value = True
        client.describe_collection.return_value = {'collection_name': SemanticConfig.from_env().collection}
        with patch.object(node, 'manifest_repository', return_value=self.manifest), \
                patch.object(node, 'get_milvus_client', return_value=client), \
                patch.object(node, 'get_bge_m3_embedding_model') as model:
            with self.assertRaises(SearchError):
                node.WrongEntrySearchNode().process(create_default_state(original_query='找错题', user_id='alice'))
        model.assert_not_called()

    def test_semantic_query_bypasses_old_chunk_fusion_and_reranker(self):
        from knowledge.processor.query_process import main_graph
        from knowledge.processor.query_process.state import create_default_state
        def semantic(state):
            state.update(semantic_retrieval=True, answer='仅有一条同型候选。')
            return state
        def classify(state):
            state['request_plan'] = {'action': 'search', 'target': 'wrong_entry', 'needs_clarification': False}
            return state
        def dispatch(state):
            state.update(route='rag', search_scope='wrong_entry')
            return state
        with ExitStack() as stack:
            for cls in (main_graph.HistoryLoadNode, main_graph.ScopeResolveNode, main_graph.ClarificationNode,
                        main_graph.AnswerOutputNode):
                stack.enter_context(patch.object(cls, 'process', side_effect=lambda s: s))
            stack.enter_context(patch.object(main_graph.RequestParseNode, 'process', side_effect=classify))
            stack.enter_context(patch.object(main_graph.DispatchNode, 'process', side_effect=dispatch))
            stack.enter_context(patch.object(main_graph.WrongEntrySearchNode, 'process', side_effect=semantic))
            rerank = stack.enter_context(patch.object(main_graph.RerankNode, 'process', side_effect=AssertionError('old rerank')))
            result = main_graph.query_app.invoke(create_default_state(original_query='找类似题', user_id='alice'))
        self.assertEqual(result['answer'], '仅有一条同型候选。')
        rerank.assert_not_called()

    def test_same_material_different_task_is_not_confirmed_same_type(self):
        group = {'id': 'g', 'notebook_id': 'book', 'material': '同一材料。'}
        a, b = self.snapshots([self.entry('q1', group_id='g'),
                               self.entry('q2', text='2020年增长率最高的是哪项？', group_id='g')], [group])
        for q in (a, b):
            q.structure = StructureExtractor().extract(q)
        findings = RelationJudge().compare(a, b)
        self.assertTrue(any(f.relation_kind == 'SHARES_MATERIAL' and f.status == 'confirmed' for f in findings))
        self.assertFalse(any(f.relation_kind == 'SAME_TYPE' and f.status == 'confirmed' for f in findings))

    def test_negation_prevents_same_type_acceptance(self):
        a, b = self.snapshots([self.entry('a', text='能够从比重资料推出的是？'),
                               self.entry('b', text='不能从比重资料推出的是？')])
        for q in (a, b):
            q.structure = StructureExtractor().extract(q)
        findings = RelationJudge().compare(a, b)
        self.assertTrue(any(f.relation_kind == 'SAME_TYPE' and f.status == 'rejected' for f in findings))

    def test_answer_letter_never_confirms_same_error(self):
        a, b = self.snapshots([self.entry('a', wrong_answer='B'), self.entry('b', wrong_answer='B')])
        findings = RelationJudge().compare(a, b, 'same_error')
        self.assertEqual(next(f.status for f in findings if f.relation_kind == 'SAME_ERROR'), 'uncertain')

    def test_cross_material_same_task_is_retrieved_at_question_level(self):
        entries = [self.entry('source'), self.entry('similar', text='2022年甲站能量是乙站的多少倍？'),
                   self.entry('different', text='该年份增长率最高的是哪项？')]
        self.publish(entries)
        retrieval = RetrievalService(self.manifest, self.vector, self.embedder, self.graph, self.config)
        result = retrieval.search(self.scope, '找类似题', 'source', 'same_type')
        self.assertEqual([c.question.entry_id for c in result.candidates], ['similar'])
        self.assertTrue(all(f.status != 'confirmed' for f in result.candidates[0].findings))
        self.assertTrue(self.graph.findings)

    def test_obsolete_generations_never_enter_vector_candidate_pool(self):
        self.publish()
        self.publish([self.entry(text='更新后的面积比值是多少？', updated_at=101), self.entry('target')])
        visible = {r['active_generation'] for r in self.manifest.active(self.scope)}
        RetrievalService(self.manifest, self.vector, self.embedder, self.graph, self.config).search(
            self.scope, '相关题', 'q1', 'related')
        self.assertTrue(self.vector.calls)
        self.assertTrue(all(set(gens) <= visible for _, gens, _ in self.vector.calls))

    def test_graph_failure_degrades_to_published_vector_candidates(self):
        self.publish([self.entry(), self.entry('target')])
        self.graph.candidates = MagicMock(side_effect=RuntimeError('down'))
        result = RetrievalService(self.manifest, self.vector, self.embedder, self.graph, self.config).search(
            self.scope, '相关题', 'q1', 'related')
        self.assertTrue(result.candidates)
        self.assertFalse(result.graph_available)

    def test_question_fusion_does_not_give_long_questions_extra_votes(self):
        baseline = RetrievalService.fuse({'stem': ['a', 'b'], 'structure': ['b', 'a']})
        duplicate = RetrievalService.fuse({'stem': ['a'] * 20 + ['b'], 'structure': ['b', 'a']})
        self.assertEqual(baseline, duplicate)

    def test_llm_cannot_replace_grounded_rules_with_invented_evidence(self):
        q = self.snapshots()[0]
        invented = TaskStructure(family='invented', evidence=[EvidenceRef(evidence_id='x', owner_key='x',
            source_hash='x', field='stem', quote='原题不存在的文字')])
        model = MagicMock()
        model.invoke.return_value.content = invented.model_dump_json()
        parsed = StructureExtractor(use_llm=True, llm=model).extract(q)
        self.assertEqual(parsed.extractor_version, 'rules-v1')

    def test_imported_wrong_explanation_label_does_not_determine_task_family(self):
        q = self.snapshots([self.entry(text='2020至2021年累计规模约为多少？',
                                       correct_answer='解析：本题考查现期比重。')])[0]
        self.assertEqual(StructureExtractor().extract(q).family, 'sum')


class AdapterContractTests(unittest.TestCase):
    def test_real_sdk_schema_and_upsert_verification_contract(self):
        from pymilvus import MilvusClient, DataType
        client = MagicMock()
        client.has_collection.return_value = False
        client.create_schema.side_effect = MilvusClient.create_schema
        repo = MilvusViewRepository(client, 'semantic_test')
        q = normalize_entries('alice', 'kb', [SemanticTests.entry()], [])[0]
        views = TokenGuard(CharacterTokenizer()).prepare(q, build_views(q), 'generation', 1, 'fake-model-v1')
        rows = FakeEmbedder().encode_views(views)
        stored = {}
        def upsert(**kwargs):
            stored.update({x['index_item_id']: x for x in kwargs['data']})
            return {'upsert_count': len(kwargs['data'])}
        client.upsert.side_effect = upsert
        client.get.side_effect = lambda **kwargs: [stored[k] for k in kwargs['ids'] if k in stored]
        repo.upsert(rows)
        repo.verify(rows)
        schema = client.create_collection.call_args.kwargs['schema'].to_dict()
        fields = {f['name']: f for f in schema['fields']}
        self.assertEqual(fields['index_item_id']['type'], DataType.VARCHAR)
        self.assertTrue(fields['index_item_id']['is_primary'])
        self.assertFalse(schema['auto_id'])
        self.assertIn('items', next(iter(stored.values()))['evidence'])
        client.drop_collection.assert_not_called()

    def test_embedding_uses_explicit_limit_and_refuses_oversize_input(self):
        from knowledge.services.wrong_entry.embedding import HybridEmbedder
        model = SimpleNamespace(model=SimpleNamespace(tokenizer=CharacterTokenizer(), encode=MagicMock(
            return_value={'dense_vecs': [[1.0, 0.0]], 'lexical_weights': [{'3': 0.5}]})))
        embedder = HybridEmbedder(limit=64, model=model)
        self.assertEqual(embedder.encode_texts(['任务']), [([1.0, 0.0], {3: 0.5})])
        self.assertEqual(model.model.encode.call_args.kwargs['max_length'], 64)
        with self.assertRaises(ValueError):
            embedder.encode_texts(['长' * 100])

    def test_request_plan_validates_semantic_intent_target(self):
        from knowledge.processor.query_process.node.request_parse_node import RequestPlan
        parsed = RequestPlan(action='search', target='wrong_entry', query='找类似题', retrieval_intent='same_type')
        self.assertEqual(parsed.retrieval_intent, 'same_type')
        with self.assertRaises(ValueError):
            RequestPlan(action='search', target='document', query='找类似题', retrieval_intent='same_type')

    def test_milvus_filter_contains_scope_generation_model_and_view(self):
        scope = AuthorizedScope(tenant_id='a"b', kb_ids=['kb'], notebook_ids=['book'])
        expr = MilvusViewRepository.expression(scope, ['g'], 'structure', 'model-v1')
        for text in ('tenant_id == "a\\"b"', 'generation in ["g"]', 'kb_id in ["kb"]',
                     'notebook_id in ["book"]', 'view_type == "structure"', 'embedding_version == "model-v1"'):
            self.assertIn(text, expr)

    def test_graph_cleaner_never_uses_legacy_item_name_or_unscoped_nodes(self):
        driver = MagicMock()
        repo = Neo4jQuestionRepository(driver)
        tx = MagicMock()
        driver.session.return_value.__enter__.return_value.execute_write.side_effect = lambda callback, *args: callback(tx, *args)
        repo.delete('alice', 'kb', 'book', 'entry')
        args = tx.run.call_args
        self.assertIn('WEPrivate {tenant_id:$tenant,kb_id:$kb}', args.args[0])
        self.assertNotIn('item_name', args.args[0])
        self.assertEqual(args.kwargs['entry'], 'entry')

    def test_intent_does_not_confuse_explaining_with_finding_others(self):
        self.assertEqual(infer_intent('讲解这题', has_current=True), 'explain')
        self.assertEqual(infer_intent('找与这题类似的题', has_current=True), 'same_type')
        self.assertEqual(infer_intent('同材料其他题', has_current=True), 'siblings')
        self.assertEqual(infer_intent('哪些题有相同错因', has_current=True), 'same_error')


if __name__ == '__main__':
    unittest.main()
