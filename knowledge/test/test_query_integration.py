"""查询图与 HTTP/SSE 的离线集成验证，不调用模型或数据库。"""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from knowledge.api.query_router import create_app
from knowledge.core.deps import get_query_service
from knowledge.processor.query_process import main_graph
from knowledge.processor.query_process.node import answer_output_node, item_name_confirm_node
from knowledge.processor.query_process.node import rerank_node, history_load_node
from knowledge.services.query_service import QueryService
from knowledge.utils import mongo_history_util, sse_util, task_util


class QueryIntegrationTests(unittest.TestCase):
    def setUp(self):
        get_query_service.cache_clear()
        self.client = TestClient(create_app())
        self.addCleanup(self.client.close)
        self.addCleanup(get_query_service.cache_clear)
        self.addCleanup(patch.stopall)
        checkpoint_app = main_graph.create_query_graph(checkpointer=InMemorySaver())
        patch.object(main_graph, 'get_checkpoint_query_app', return_value=checkpoint_app).start()
        self.history = patch.object(item_name_confirm_node, "get_recent_messages", return_value=[]).start()
        patch.object(history_load_node, 'get_recent_messages', self.history).start()
        # 这些用例验证资料检索分支，意图识别独立使用替身
        def classify(state):
            state['request_plan'] = {'action': 'search', 'target': 'document', 'notebook_name': '',
                'query': state['original_query'], 'is_followup': False, 'needs_clarification': False, 'clarification': ''}
            state['route'] = 'rag'
            state['route_reason'] = '查询资料'
            return state
        patch.object(main_graph.RequestParseNode, 'process', side_effect=classify).start()
        self.save = patch.object(answer_output_node, "save_chat_message", return_value="message-id").start()
        self.extract = patch.object(
            item_name_confirm_node.ItemNameExtractor, "extract_item_name",
            return_value={"item_names": ["万用表"], "rewritten_query": "万用表如何测量电阻？"},
        ).start()
        patch.object(
            item_name_confirm_node.ItemNameAligner, "match_align_filter",
            return_value=(["RS-12"], []),
        ).start()
        # 保留各节点实际的 BaseNode 包装；搜索替身返回整个 state，验证并行隔离。
        self.search_mocks = []
        for cls, field, value in [
            (main_graph.VectorSearchNode, "embedding_chunks", [{"entity": {"chunk_id": "1", "content": "电阻测量说明"}}]),
            (main_graph.HyDeSearchNode, "hyde_embedding_chunks", []),
            (main_graph.KnowledgeGraphSearchNode, "kg_chunks", []),
            (main_graph.McpSearchNode, "web_search_docs", []),
        ]:
            def search(state, field=field, value=value):
                state[field] = value
                if field == "kg_chunks":
                    state["kg_triples"] = ["万用表支持电阻测量"]
                return state
            self.search_mocks.append(patch.object(cls, "process", side_effect=search).start())
        model = MagicMock()
        model.compute_score.side_effect = lambda sentence_pairs: [1.0] * len(sentence_pairs)
        patch.object(rerank_node, "get_reranker_model", return_value=model).start()
        self.llm = MagicMock()
        self.llm.invoke.return_value = SimpleNamespace(content="先选择电阻档。")
        self.llm.stream.return_value = iter([
            SimpleNamespace(content="先选择"), SimpleNamespace(content="电阻档。"),
        ])
        patch.object(answer_output_node, "get_llm_client", return_value=self.llm).start()

    def test_run_query_returns_complete_final_state(self):
        result = main_graph.test_run_query(
            query="RS-12 数字万用表如何测量电阻？",
            session_id="test-run-query",
            is_stream=False,
        )
        self.assertEqual(result["answer"], "先选择电阻档。")
        self.assertEqual(result["session_id"], "test-run-query")
        self.assertEqual(result["item_names"], ["RS-12"])
        self.assertTrue(result["reranked_docs"])
        self.assertIn("万用表如何测量电阻？", result["prompt"])
        self.assertEqual([m.call_count for m in self.search_mocks], [1, 1, 1, 1])
        self.assertEqual(self.save.call_count, 2)

    def test_non_stream_query_runs_parallel_graph_and_saves_history(self):
        response = self.client.post("/query", json={"query": "如何测量电阻？", "session_id": "session-1", "is_stream": False})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["answer"], "先选择电阻档。")
        self.assertEqual(response.json()["session_id"], "session-1")
        self.assertEqual([m.call_count for m in self.search_mocks], [1, 1, 1, 1])
        self.assertEqual(self.save.call_count, 2)
        self.assertEqual(self.save.call_args_list[0].kwargs["text"], "如何测量电阻？")
        self.assertEqual(self.save.call_args_list[1].kwargs["role"], "assistant")

    def test_stream_uses_task_id_and_finishes_with_complete_answer(self):
        response = self.client.post("/query", json={"query": "如何测量电阻？", "session_id": "session-2", "is_stream": True})
        self.assertEqual(response.status_code, 200, response.text)
        task_id = response.json()["task_id"]
        self.assertNotEqual(task_id, response.json()["session_id"])
        stream = self.client.get(f"/stream/{task_id}")
        self.assertEqual(stream.status_code, 200)
        self.assertIn("event: ready", stream.text)
        self.assertIn("event: progress", stream.text)
        self.assertIn('event: summary', stream.text)
        self.assertIn('这个问题进入学习资料或错题检索分支', stream.text)
        self.assertIn("查询知识图谱", stream.text)
        deltas = []
        final = None
        for block in stream.text.strip().split("\n\n"):
            event, data = block.split("\n", 1)
            payload = json.loads(data.removeprefix("data: "))
            if event == "event: delta":
                deltas.append(payload["delta"])
            elif event == "event: final":
                final = payload["answer"]
        self.assertEqual("".join(deltas), "先选择电阻档。")
        self.assertEqual(final, "先选择电阻档。")
        self.assertIsNone(sse_util.get_sse_queue(task_id))
        self.assertEqual(task_util.get_task_status(task_id), "completed")

    def test_stream_is_enabled_when_request_omits_flag(self):
        response = self.client.post('/query', json={'query': '查询学习资料'})
        self.assertEqual(response.status_code, 200, response.text)
        task_id = response.json()['task_id']
        stream = self.client.get(f'/stream/{task_id}')
        self.assertIn('event: summary', stream.text)
        self.assertIn('event: delta', stream.text)
        self.assertIn('event: final', stream.text)

    def test_existing_answer_skips_search_and_llm(self):
        self.extract.return_value = {"item_names": [], "rewritten_query": "它是什么？"}
        response = self.client.post("/query", json={"query": "它是什么？", "is_stream": False})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn("无法识别", response.json()["answer"])
        self.llm.invoke.assert_not_called()
        self.assertTrue(all(m.call_count == 0 for m in self.search_mocks))
        self.assertEqual(self.save.call_count, 2)

    def test_non_stream_failure_returns_http_error(self):
        self.extract.side_effect = RuntimeError("model unavailable")
        response = self.client.post("/query", json={"query": "测试失败", "is_stream": False})
        self.assertEqual(response.status_code, 500)
        self.assertIn("model unavailable", response.json()["detail"])

    def test_stream_failure_sends_error_and_marks_failed(self):
        self.extract.side_effect = RuntimeError("model unavailable")
        response = self.client.post("/query", json={"query": "测试失败", "is_stream": True})
        task_id = response.json()["task_id"]
        stream = self.client.get(f"/stream/{task_id}")
        self.assertIn("event: error", stream.text)
        self.assertNotIn("event: final", stream.text)
        self.assertEqual(task_util.get_task_status(task_id), "failed")
        self.assertIsNone(sse_util.get_sse_queue(task_id))

    def test_partial_llm_stream_is_reported_as_failure(self):
        def broken_stream():
            yield SimpleNamespace(content="部分答案")
            raise RuntimeError("stream interrupted")
        self.llm.stream.return_value = broken_stream()
        response = self.client.post("/query", json={"query": "测试流式失败", "is_stream": True})
        task_id = response.json()["task_id"]
        stream = self.client.get(f"/stream/{task_id}")
        self.assertIn("部分答案", stream.text)
        self.assertIn("event: error", stream.text)
        self.assertNotIn("event: final", stream.text)
        self.assertEqual(task_util.get_task_status(task_id), "failed")
        self.save.assert_not_called()

    def test_history_is_used_for_product_and_answer_prompts(self):
        self.history.return_value = [{"_id": "history-id", "role": "user", "text": "我使用RS-12", "item_names": ["RS-12"]}]
        response = self.client.post("/query", json={"query": "它怎么测电阻？", "session_id": "session-3", "is_stream": False})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn("我使用RS-12", self.extract.call_args.args[1])
        self.assertIn("用户: 我使用RS-12", self.llm.invoke.call_args.args[0])

    def test_missing_history_database_does_not_prevent_query(self):
        self.history.side_effect = ValueError("MongoDB not configured")
        response = self.client.post("/query", json={"query": "如何测电阻？", "is_stream": False})
        self.assertEqual(response.status_code, 200, response.text)

    def test_history_api_serialization_and_limit_validation(self):
        records = [{"_id": "id-1", "session_id": "session-1", "role": "user", "text": "问题", "ts": 1.0}]
        with patch.object(mongo_history_util, "get_recent_messages", return_value=records), \
                patch.object(mongo_history_util, "clear_history", return_value=1):
            response = self.client.get("/history/session-1?limit=10")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["items"][0]["_id"], "id-1")
            self.assertEqual(self.client.delete("/history/session-1").json()["deleted_count"], 1)
        self.assertEqual(self.client.get("/history/session-1?limit=0").status_code, 422)

    def test_recent_history_selects_latest_records_in_chronological_order(self):
        class Cursor:
            def __init__(self, records):
                self.records = records
            def sort(self, field, direction):
                self.records = sorted(self.records, key=lambda row: row[field], reverse=direction == -1)
                return self
            def limit(self, count):
                self.records = self.records[:count]
                return self
            def __iter__(self):
                return iter(self.records)
        collection = MagicMock()
        collection.find.return_value = Cursor([{"ts": i} for i in range(15)])
        with patch.object(mongo_history_util, "get_history_mongo_tool", return_value=SimpleNamespace(chat_message=collection)):
            result = mongo_history_util.get_recent_messages("session-1", limit=3)
        self.assertEqual([record["ts"] for record in result], [12, 13, 14])
        collection.find.assert_called_once_with({"session_id": "session-1", "user_id": {'$exists': False}})

    def test_history_format_does_not_make_context_budget_negative(self):
        node = answer_output_node.AnswerOutputNode()
        text, remaining = node._format_chat_history([{"role": "user", "text": "x" * 100}], 10)
        self.assertEqual(text, "")
        self.assertEqual(remaining, 10)

    def test_chat_page_is_served(self):
        response = self.client.get("/chat.html")
        self.assertEqual(response.status_code, 200)
        self.assertIn("/stream/${task_id}", response.text)


if __name__ == "__main__":
    unittest.main()
