"""知识库注册表：每个 KB 一个 Chroma collection + 独立 BM25 索引。

数据：
- kb_registry.json 在仓库根存放元数据
- chroma_db/ 物理目录共用一个，但 collection_name 隔离
- data/<kb_id>/ 是该 KB 的源文档目录（ingest 用）
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from typing import List, Optional

from pydantic import BaseModel, Field

from src.config import CHROMA_PERSIST_DIR, DATA_DIR

REGISTRY_FILE = os.path.join(os.path.dirname(CHROMA_PERSIST_DIR), "kb_registry.json")
DEFAULT_KB_ID = "notes"
DEFAULT_KB_NAME = "错题库"

_lock = threading.Lock()


class KnowledgeBase(BaseModel):
    id: str = Field(..., description="kebab-case，只能用 [a-z0-9-_]")
    name: str
    description: str = ""
    created_at: int = Field(default_factory=lambda: int(time.time() * 1000))
    is_default: bool = False


def _kb_data_dir(kb_id: str) -> str:
    return os.path.join(DATA_DIR, kb_id)


def collection_name(kb_id: str) -> str:
    return f"kb_{kb_id}"


def _seed_default() -> List[KnowledgeBase]:
    return [
        KnowledgeBase(
            id=DEFAULT_KB_ID,
            name=DEFAULT_KB_NAME,
            description="错题本同步到此库",
            is_default=True,
        )
    ]


def _read_raw() -> List[KnowledgeBase]:
    if not os.path.exists(REGISTRY_FILE):
        return _seed_default()
    try:
        with open(REGISTRY_FILE, "r", encoding="utf-8") as f:
            raw = json.load(f)
        return [KnowledgeBase(**item) for item in raw]
    except Exception as e:
        print(f"[kb] 注册表读取失败，重建默认: {e}")
        return _seed_default()


def _persist(items: List[KnowledgeBase]) -> None:
    os.makedirs(os.path.dirname(REGISTRY_FILE) or ".", exist_ok=True)
    with open(REGISTRY_FILE, "w", encoding="utf-8") as f:
        json.dump([k.model_dump() for k in items], f, ensure_ascii=False, indent=2)


def list_kbs() -> List[KnowledgeBase]:
    with _lock:
        items = _read_raw()
        # 保证默认库一定存在
        if not any(k.id == DEFAULT_KB_ID for k in items):
            items.insert(0, _seed_default()[0])
            _persist(items)
        return items


def get_kb(kb_id: str) -> Optional[KnowledgeBase]:
    return next((k for k in list_kbs() if k.id == kb_id), None)


def resolve_kb_id(kb_id: Optional[str]) -> str:
    """规则：None / 空 / 未注册 → 默认 notes 库。"""
    if not kb_id:
        return DEFAULT_KB_ID
    return kb_id if get_kb(kb_id) else DEFAULT_KB_ID


_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")


def create_kb(kb_id: str, name: str, description: str = "") -> KnowledgeBase:
    if not _ID_RE.match(kb_id):
        raise ValueError("kb_id 只能包含小写字母/数字/-/_，1-32 字符，首字符为字母数字")
    with _lock:
        items = _read_raw()
        if any(k.id == kb_id for k in items):
            raise ValueError(f"知识库 '{kb_id}' 已存在")
        kb = KnowledgeBase(id=kb_id, name=name or kb_id, description=description)
        items.append(kb)
        _persist(items)
        os.makedirs(_kb_data_dir(kb_id), exist_ok=True)
        return kb


def delete_kb(kb_id: str) -> bool:
    if kb_id == DEFAULT_KB_ID:
        raise ValueError("默认错题库不可删除")
    with _lock:
        items = _read_raw()
        before = len(items)
        items = [k for k in items if k.id != kb_id]
        if len(items) == before:
            return False
        _persist(items)
    # Chroma collection 由调用方在 retrieval 层删（避免循环 import）
    return True


def rename_kb(kb_id: str, name: str, description: Optional[str] = None) -> KnowledgeBase:
    with _lock:
        items = _read_raw()
        for k in items:
            if k.id == kb_id:
                k.name = name or k.name
                if description is not None:
                    k.description = description
                _persist(items)
                return k
        raise ValueError(f"知识库 '{kb_id}' 不存在")


def kb_data_dir(kb_id: str) -> str:
    """对外暴露：某 KB 的 ingest 源目录。"""
    d = _kb_data_dir(kb_id)
    os.makedirs(d, exist_ok=True)
    return d
