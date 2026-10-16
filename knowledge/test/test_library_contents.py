"""已发布快照的查看、移除范围与简介保护。"""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from knowledge.api import document_library_router as api
from knowledge.repositories.wrong_entry_manifest import ManifestRepository
from knowledge.services import document_library_service as libraries
from knowledge.services import library_content_service as service
from knowledge.services.wrong_entry.normalize import normalize_entries


class LibraryContentTests(unittest.TestCase):
    kb = '12345678-1234-4234-8234-123456789abc'

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.addCleanup(patch.stopall)
        self.manifest = ManifestRepository(Path(directory.name) / 'manifest.sqlite')
        patch.object(service, 'manifest_repository', return_value=self.manifest).start()
        self.row = {'id': self.kb, 'user_id': 'alice', 'description': '', 'status': 'ready', 'cancel_requested': False}
        patch.object(libraries, 'owned_library', side_effect=self.owned).start()
        self.store = MagicMock()
        patch.object(libraries, 'collection', return_value=self.store).start()
        for owner, kb in [('alice', self.kb), ('bob', self.kb), ('alice', 'other')]:
            self.publish(owner, kb)

    def owned(self, owner, ident):
        if owner != 'alice' or ident != self.kb:
            raise KeyError('missing')
        return dict(self.row)

    def publish(self, owner, kb):
        entries = [dict(id='a', user_id=owner, notebook_id='book', title='分式方程',
            question='<p>解方程 A.</p>', correct_answer='<p>x=1</p>', wrong_answer='<p>x=2</p>',
            tags=['增根'], subject='数学', updated_at=1)]
        questions = normalize_entries(owner, kb, entries, [])
        job = self.manifest.begin(questions, 'fixture')
        self.manifest.activate(job, {item.generation: ['fixture-view'] for item in job.items})

    def test_list_search_pagination_and_detail_use_published_owner_snapshot(self):
        result = service.list_questions('alice', self.kb, '增根')
        self.assertEqual(result['total'], 1)
        self.assertEqual(result['items'][0]['entry_id'], 'a')
        self.assertNotIn('reference_answer', result['items'][0])
        self.assertEqual(service.list_questions('alice', self.kb, offset=1)['items'], [])
        self.assertEqual(service.list_questions('alice', self.kb, '无匹配')['total'], 0)
        detail = service.question_detail('alice', self.kb, 'book', 'a')
        self.assertEqual(detail['reference_answer'], 'x=1')
        self.assertEqual(detail['student_answer'], 'x=2')
        with self.assertRaises(KeyError):
            service.question_detail('alice', self.kb, 'other-book', 'a')
        with self.assertRaises(KeyError):
            service.list_questions('bob', self.kb)

    def test_tombstone_hides_removed_question_only_in_target_library(self):
        self.manifest.delete('alice', self.kb, 'book', 'a')
        self.assertEqual(service.list_questions('alice', self.kb)['total'], 0)
        from knowledge.schema.wrong_entry_semantic import AuthorizedScope
        for owner, kb in [('bob', self.kb), ('alice', 'other')]:
            self.assertEqual(len(self.manifest.active(AuthorizedScope(tenant_id=owner, kb_ids=[kb]))), 1)

    def test_summary_uses_content_and_updates_only_unchanged_description(self):
        model = MagicMock()
        model.invoke.return_value = SimpleNamespace(content='{"description":"涵盖分式方程与增根检验，帮助掌握解题步骤。"}')
        with patch('knowledge.utils.llm_client_util.get_llm_client', return_value=model):
            service.summarize_library('alice', self.kb, '# 分式方程\n![image](data:image/png;base64,secret)')
        self.assertIn('增根', model.invoke.call_args.args[0][1][1])
        self.assertNotIn('base64', model.invoke.call_args.args[0][1][1])
        query, update = self.store.update_one.call_args.args
        self.assertEqual(query['description'], '')
        self.assertEqual(query['user_id'], 'alice')
        self.assertTrue(update['$set']['description_auto'])
        self.assertLessEqual(len(update['$set']['description']), 200)

    def test_manual_description_and_summary_failures_preserve_metadata(self):
        self.row['description'] = '我的简介'
        with patch('knowledge.utils.llm_client_util.get_llm_client') as model:
            service.summarize_library('alice', self.kb)
            model.assert_not_called()
        self.store.update_one.assert_not_called()
        self.row['description'] = ''
        model = MagicMock()
        for content in ('not json', '{"description":" "}', '{"description":123}'):
            model.invoke.return_value = SimpleNamespace(content=content)
            with patch('knowledge.utils.llm_client_util.get_llm_client', return_value=model):
                service.summarize_library('alice', self.kb)
        self.store.update_one.assert_not_called()

    def test_generated_description_can_refresh_and_clear_when_empty(self):
        self.row.update(description='旧自动简介', description_auto=True)
        self.manifest.delete('alice', self.kb, 'book', 'a')
        service.summarize_library('alice', self.kb)
        self.assertEqual(self.store.update_one.call_args.args[1]['$set']['description'], '')

    def test_routes_require_auth_and_scoped_removal_before_acknowledging(self):
        app = FastAPI()
        app.include_router(api.router)
        url = f'/knowledge/libraries/{self.kb}/entries'
        with TestClient(app) as client:
            self.assertEqual(client.get(url).status_code, 401)
            with patch.object(api, 'verified_owner', return_value='alice'):
                self.assertEqual(client.get(url).json()['total'], 1)
                with patch('knowledge.api.notebook_index_router.delete_entry_index') as remove, \
                        patch.object(service, 'summarize_library'):
                    result = client.delete(url + '/book/a')
                    self.assertEqual(result.status_code, 200)
                    self.assertTrue(result.json()['removed'])
                    remove.assert_called_once_with('alice', self.kb, 'book', 'a')
                with patch('knowledge.api.notebook_index_router.delete_entry_index', side_effect=RuntimeError('secret')):
                    result = client.delete(url + '/book/a')
                    self.assertEqual(result.status_code, 503)
                    self.assertNotIn('secret', result.text)
            with patch.object(api, 'verified_owner', return_value='bob'), \
                    patch('knowledge.api.notebook_index_router.delete_entry_index') as remove:
                self.assertEqual(client.delete(url + '/book/a').status_code, 404)
                remove.assert_not_called()
