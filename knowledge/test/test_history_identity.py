"""对话身份一致性和旧会话迁移边界。"""
import hashlib
import unittest
from uuid import uuid4
from unittest.mock import MagicMock, patch

from fastapi import HTTPException
from fastapi.testclient import TestClient

from knowledge.api.query_router import create_app
from knowledge.core.deps import get_query_service
from knowledge.services.query_service import QueryService
from knowledge.utils import mongo_history_util as history


class HistoryIdentityTests(unittest.TestCase):
    def setUp(self):
        self.service = MagicMock()
        self.service.generate_session_id.return_value = 'generated-session'
        self.service.generate_task_id.return_value = 'generated-task'
        self.service.get_error.return_value = ''
        self.service.get_answer.return_value = 'ok'
        self.service.get_history.return_value = []
        self.service.clear_history.return_value = 2
        app = create_app()
        app.dependency_overrides[get_query_service] = lambda: self.service
        self.client = TestClient(app)
        self.headers = {'Authorization': 'Bearer valid-token'}

    def test_selected_and_unselected_queries_have_same_owner(self):
        with patch('knowledge.api.notebook_index_router.verified_owner', return_value='alice'):
            for stream in (False, True):
                for kb_ids in ([], [str(uuid4())]):
                    response = self.client.post('/query', headers=self.headers, json={
                        'query': '你好', 'session_id': 'same-session',
                        'is_stream': stream, 'kb_ids': kb_ids,
                    })
                    self.assertEqual(response.status_code, 200)
                    args = self.service.run_query_graph.call_args
                    self.assertEqual(args.args[1], 'same-session')
                    self.assertEqual(args.kwargs['user_id'], 'alice')
                    self.assertEqual(args.kwargs.get('search_scope', ''), 'wrong_entry' if kb_ids else '')

    def test_history_read_and_delete_use_authenticated_owner(self):
        with patch('knowledge.api.notebook_index_router.verified_owner', return_value='alice'):
            self.assertEqual(self.client.get('/history/same-session', headers=self.headers).status_code, 200)
            self.assertEqual(self.client.delete('/history/same-session', headers=self.headers).status_code, 200)
        self.service.get_history.assert_called_once_with('same-session', 50, user_id='alice')
        self.service.clear_history.assert_called_once_with('same-session', user_id='alice')

    def test_invalid_login_is_not_downgraded_to_anonymous(self):
        with patch('knowledge.api.notebook_index_router.verified_owner', side_effect=HTTPException(401, 'invalid')):
            for method, path in (('post', '/query'), ('get', '/history/s'), ('delete', '/history/s')):
                kwargs = {'json': {'query': '你好'}} if method == 'post' else {}
                self.assertEqual(getattr(self.client, method)(path, headers=self.headers, **kwargs).status_code, 401)
        self.service.run_query_graph.assert_not_called()
        self.service.get_history.assert_not_called()
        self.service.clear_history.assert_not_called()

    def test_anonymous_query_and_private_library_boundary(self):
        self.assertEqual(self.client.post('/query', json={'query': '你好', 'is_stream': False}).status_code, 200)
        self.assertEqual(self.service.run_query_graph.call_args.kwargs['user_id'], '')
        self.assertEqual(self.client.post('/query', json={'query': '你好', 'kb_ids': [str(uuid4())]}).status_code, 401)

    def test_service_forwards_owner_to_storage(self):
        with patch.object(history, 'get_recent_messages', return_value=[]) as read, \
                patch.object(history, 'clear_history', return_value=2) as clear:
            service = QueryService()
            service.get_history('session', user_id='alice')
            service.clear_history('session', user_id='alice')
        read.assert_called_once_with('session', limit=50, user_id='alice')
        clear.assert_called_once_with('session', user_id='alice')


class LegacyHistoryTests(unittest.TestCase):
    def session(self, owner):
        return f'notes-{hashlib.sha256(owner.encode()).hexdigest()}-{uuid4()}'

    def test_read_claims_only_current_owners_legacy_messages(self):
        mongo = MagicMock()
        mongo.chat_message.find.return_value.sort.return_value.limit.return_value = []
        session = self.session('alice')
        with patch.object(history, 'get_history_mongo_tool', return_value=mongo):
            history.get_recent_messages(session, user_id='alice')
        mongo.chat_message.update_many.assert_called_once_with(
            {'session_id': session, 'user_id': {'$exists': False}}, {'$set': {'user_id': 'alice'}})
        mongo.chat_message.find.assert_called_once_with({'session_id': session, 'user_id': 'alice'})

    def test_foreign_arbitrary_malformed_and_anonymous_sessions_are_not_claimed(self):
        mongo = MagicMock()
        own = self.session('alice')
        for session, owner in ((self.session('bob'), 'alice'), ('arbitrary', 'alice'),
                               (own + '-bad', 'alice'), (own, None)):
            history.claim_legacy_notes_history(mongo, session, owner)
        mongo.chat_message.update_many.assert_not_called()

    def test_delete_claims_legacy_records_before_scoped_deletion(self):
        mongo = MagicMock()
        mongo.chat_message.delete_many.return_value.deleted_count = 2
        session = self.session('alice')
        with patch.object(history, 'get_history_mongo_tool', return_value=mongo):
            self.assertEqual(history.clear_history(session, user_id='alice'), 2)
        mongo.chat_message.update_many.assert_called_once()
        mongo.chat_message.delete_many.assert_called_once_with({'session_id': session, 'user_id': 'alice'})


if __name__ == '__main__':
    unittest.main()
