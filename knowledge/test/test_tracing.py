"""验证真实 SDK 上传边界的脱敏及 LangGraph 父子追踪，不访问外部服务。"""

import copy
import json
import os
from typing import TypedDict
from unittest import TestCase
from unittest.mock import patch
from uuid import uuid4

from langchain_core.tracers.langchain import LangChainTracer
from langgraph.graph import StateGraph, START, END
from langsmith import Client, tracing_context
from langsmith.schemas import LangSmithInfo

from knowledge.core import tracing


class TraceState(TypedDict):
    stats_access_token: str
    answer: str


class TraceTests(TestCase):
    def client(self):
        client = Client(api_key="test-only-key", api_url="https://api.smith.langchain.com",
                        auto_batch_tracing=False, info=LangSmithInfo(),
                        anonymizer=tracing.redact_trace_data)
        self.addCleanup(client.close)
        return client

    def test_transport_redacts_inputs_outputs_metadata_and_errors_without_mutation(self):
        client = self.client()
        credential = "private-login-token"
        data = {"state": {"stats_access_token": credential},
                "messages": [{"authorization": "Bearer " + credential}], "question": "一次方程"}
        original = copy.deepcopy(data)
        run_id = uuid4()
        with patch.dict(os.environ, {"LANGSMITH_API_KEY": "private-test-key"}), \
                patch.object(Client, "request_with_retries") as send:
            client.create_run("query", data, "chain", id=run_id,
                              extra={"metadata": {"api_key": "private-test-key", "task_id": "t1"}})
            client.update_run(run_id, outputs=data,
                              error="request failed: Bearer " + credential + " private-test-key")
        payload = " ".join(str(call.kwargs["request_kwargs"].get("data", ""))
                           for call in send.call_args_list)
        self.assertNotIn(credential, payload)
        self.assertNotIn("private-test-key", payload)
        self.assertIn("REDACTED", payload)
        self.assertEqual(data, original)
        self.assertIn("t1", payload)

    def test_real_graph_traces_parent_and_child_with_task_metadata(self):
        client = self.client()
        workflow = StateGraph(TraceState)
        workflow.add_node("answer", lambda state: {"answer": "已回答"})
        workflow.add_edge(START, "answer")
        workflow.add_edge("answer", END)
        graph = workflow.compile()
        config = tracing.graph_trace_config("knowledge-query", "task-1", session_id="session-1")
        config["callbacks"] = [LangChainTracer(client=client, project_name="offline-test")]
        state = {"stats_access_token": "private-login-token", "answer": ""}
        with tracing_context(enabled=True, client=client), patch.object(Client, "request_with_retries") as send:
            result = graph.invoke(state, config=config)
        bodies = [json.loads(call.kwargs["request_kwargs"]["data"]) for call in send.call_args_list
                  if call.args[0] == "POST"]
        root = next(body for body in bodies if body["name"] == "knowledge-query")
        child = next(body for body in bodies if body["name"] == "answer")
        self.assertEqual(child["parent_run_id"], root["id"])
        self.assertEqual(root["session_name"], "offline-test")
        self.assertEqual(root["extra"]["metadata"]["task_id"], "task-1")
        self.assertEqual(child["extra"]["metadata"]["session_id"], "session-1")
        self.assertNotIn("private-login-token", str(send.call_args_list))
        self.assertEqual(result["stats_access_token"], "private-login-token")
        self.assertEqual(result["answer"], "已回答")

    def test_configuration_installs_one_shared_client_after_env_load(self):
        with patch.object(tracing, "_client", None), \
                patch.dict(os.environ, {"LANGSMITH_TRACING": "true"}), \
                patch("langsmith.Client") as factory, patch("langsmith.configure") as configure:
            tracing.configure_tracing()
            tracing.configure_tracing()
        factory.assert_called_once_with(anonymizer=tracing.redact_trace_data)
        configure.assert_called_once_with(client=factory.return_value)

    def test_disabled_configuration_does_not_create_client(self):
        with patch.dict(os.environ, {"LANGSMITH_TRACING": "false"}), \
                patch("langsmith.Client") as factory:
            tracing.configure_tracing()
        factory.assert_not_called()
