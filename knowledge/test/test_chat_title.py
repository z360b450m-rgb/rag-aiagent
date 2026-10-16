"""三轮对话命名、身份边界和模型输出验证。"""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from knowledge.api.chat_title_router import router
from knowledge.services.chat_title_service import generate_chat_title


class ChatTitleTests(unittest.TestCase):
    def setUp(self):
        self.records = [dict(role=role, text=f'{role}-{i}') for i in range(3)
                        for role in ('user', 'assistant')]
        self.read = patch('knowledge.services.chat_title_service.get_recent_messages',
                          return_value=self.records).start()
        self.client = MagicMock()
        self.client.invoke.return_value = SimpleNamespace(content='{"title":"分式方程学习"}')
        self.model = patch('knowledge.utils.llm_client_util.get_llm_client',
                           return_value=self.client).start()
        self.addCleanup(patch.stopall)

    def test_reads_only_owner_history_and_generates_from_complete_pairs(self):
        self.records.insert(0, {'role': 'assistant', 'text': 'unpaired'})
        self.records.append({'role': 'user', 'text': 'unfinished'})
        self.assertEqual(generate_chat_title('session', 'alice'), '分式方程学习')
        self.read.assert_called_once_with('session', limit=20, user_id='alice')
        messages = self.client.invoke.call_args.args[0]
        pairs = json.loads(messages[1][1])
        self.assertEqual(len(pairs), 3)
        self.assertNotIn('unpaired', messages[1][1])
        self.assertNotIn('unfinished', messages[1][1])

    def test_requires_three_complete_rounds_before_calling_model(self):
        self.records.pop()
        with self.assertRaises(ValueError):
            generate_chat_title('session', 'alice')
        self.model.assert_not_called()

    def test_invalid_model_output_is_not_used_as_title(self):
        for content in ('not json', '{"title":" "}', '{"title":"a\\nb"}',
                        json.dumps({'title': 'a' * 33}), '{"title":123}'):
            self.client.invoke.return_value.content = content
            with self.subTest(content=content), self.assertRaises(ValueError):
                generate_chat_title('session', 'alice')


class ChatTitleRouteTests(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        app.include_router(router)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def test_authentication_and_verified_owner(self):
        with patch('knowledge.api.chat_title_router.verified_owner', return_value='alice') as owner, \
                patch('knowledge.api.chat_title_router.generate_chat_title', return_value='数学复习') as generate:
            self.assertEqual(self.client.post('/chat-title', json={'session_id': 's'}).status_code, 401)
            generate.assert_not_called()
            response = self.client.post('/chat-title', json={'session_id': 's'},
                                        headers={'Authorization': 'Bearer valid'})
        self.assertEqual(response.json(), {'title': '数学复习'})
        owner.assert_called_once_with('Bearer valid')
        generate.assert_called_once_with('s', 'alice')

    def test_invalid_login_and_model_failure(self):
        with patch('knowledge.api.chat_title_router.verified_owner', side_effect=HTTPException(401, 'invalid')):
            response = self.client.post('/chat-title', json={'session_id': 's'},
                                        headers={'Authorization': 'Bearer invalid'})
            self.assertEqual(response.status_code, 401)
        with patch('knowledge.api.chat_title_router.verified_owner', return_value='alice'), \
                patch('knowledge.api.chat_title_router.generate_chat_title', side_effect=RuntimeError('secret')):
            response = self.client.post('/chat-title', json={'session_id': 's'},
                                        headers={'Authorization': 'Bearer valid'})
            self.assertEqual(response.status_code, 503)
            self.assertNotIn('secret', response.text)
