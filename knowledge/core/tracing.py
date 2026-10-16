"""LangSmith 启动配置及上传前脱敏，不修改业务 state。"""

import os
import re
from threading import Lock


_client = None
_lock = Lock()
_REDACTED = "[REDACTED]"
_BEARER = re.compile(r"\bBearer\s+[^\s\"',;}]+", re.IGNORECASE)


def _is_secret_key(key: str) -> bool:
    name = key.lower().replace("-", "_")
    return name in {"authorization", "password", "secret", "token", "api_key"} or name.endswith(
        ("_access_token", "_api_key", "_access_key", "_secret_key", "_password", "_secret")
    )


def redact_trace_data(data):
    """递归遮盖凭据字段、Bearer 文本和已配置的密钥值。"""
    secrets = sorted(
        {value for key, value in os.environ.items() if _is_secret_key(key) and len(value) >= 8},
        key=len, reverse=True,
    )

    def redact(value):
        if isinstance(value, dict):
            return {key: _REDACTED if _is_secret_key(str(key)) else redact(item)
                    for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [redact(item) for item in value]
        if isinstance(value, str):
            value = _BEARER.sub("Bearer " + _REDACTED, value)
            for secret in secrets:
                value = value.replace(secret, _REDACTED)
        return value

    return redact(data)


def configure_tracing() -> None:
    """在 .env 加载后安装共享客户端；关闭追踪时不创建客户端。"""
    global _client
    if os.getenv("LANGSMITH_TRACING", "").strip().lower() != "true":
        return
    with _lock:
        if _client is None:
            from langsmith import Client, configure

            client = Client(anonymizer=redact_trace_data)
            configure(client=client)
            _client = client


def graph_trace_config(flow: str, task_id: str, *, session_id: str = "") -> dict:
    """只向 metadata 添加任务定位字段，不复制整个 state。"""
    metadata = {"task_id": task_id, "flow": flow}
    if session_id:
        metadata["session_id"] = session_id
    return {"run_name": flow, "tags": ["shopkeeper-brain", flow], "metadata": metadata}
