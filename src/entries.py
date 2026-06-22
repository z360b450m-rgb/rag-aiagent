"""错题本 entry 实时同步：upsert + delete。

Chroma 用 metadata.entry_id 作为业务主键。upsert 时先删该 entry 的所有 chunk，
再写新 chunk；这样能稳定地处理重复同步。
"""
from typing import List, Optional

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field

from src.kb import resolve_kb_id
from src.retrieval import get_vectorstore, reset_kb_caches


_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=80,
    separators=["\n\n", "\n", "。", "！", "？", "; ", ", ", " ", ""],
)


class NoteEntryPayload(BaseModel):
    id: str
    question: str = ""
    correctAnswer: str = ""
    wrongAnswer: str = ""
    subject: str = ""
    tags: List[str] = Field(default_factory=list)
    title: Optional[str] = ""
    source: Optional[str] = ""
    kbId: Optional[str] = None  # 错题归属的知识库；空则默认 notes


def entry_to_text(p: NoteEntryPayload) -> str:
    return _entry_to_text(p)


def _entry_to_text(p: NoteEntryPayload) -> str:
    """把错题字段拼成检索友好的文本。"""
    parts = []
    if p.title:
        parts.append(f"标题：{p.title}")
    if p.subject:
        parts.append(f"学科：{p.subject}")
    if p.tags:
        parts.append("标签：" + "、".join(p.tags))
    if p.question:
        parts.append(f"题目：\n{p.question}")
    if p.wrongAnswer:
        parts.append(f"我的错误答案：\n{p.wrongAnswer}")
    if p.correctAnswer:
        parts.append(f"正确答案与解析：\n{p.correctAnswer}")
    return "\n\n".join(parts).strip()


def delete_entry(entry_id: str, kb_id: Optional[str] = None) -> int:
    """按 entry_id 删除某 KB 内该错题的所有 chunk。返回删除数量。

    kb_id 为空时会扫描所有 KB（防止改了归属之后旧库还残留）。
    """
    from src.kb import list_kbs

    total = 0
    target_kbs = [kb_id] if kb_id else [k.id for k in list_kbs()]
    for kid in target_kbs:
        kid = resolve_kb_id(kid)
        vs = get_vectorstore(kid)
        raw = vs.get(where={"entry_id": entry_id})
        ids = raw.get("ids", [])
        if ids:
            vs.delete(ids=ids)
            reset_kb_caches(kid)
            total += len(ids)
    return total


def upsert_entry(payload: NoteEntryPayload) -> dict:
    """先在所有 KB 中删旧 chunk（应对换库），再写到目标 KB。"""
    target_kb = resolve_kb_id(payload.kbId)
    deleted = delete_entry(payload.id, kb_id=None)  # 全库清旧

    text = _entry_to_text(payload)
    if not text:
        return {"entry_id": payload.id, "kb_id": target_kb, "deleted": deleted, "inserted": 0}

    base_meta = {
        "entry_id": payload.id,
        "source": f"note:{payload.id}",
        "subject": payload.subject or "",
        "tags": "、".join(payload.tags) if payload.tags else "",
        "kb_id": target_kb,
    }
    doc = Document(page_content=text, metadata=base_meta)
    chunks = _splitter.split_documents([doc])
    if not chunks:
        return {"entry_id": payload.id, "kb_id": target_kb, "deleted": deleted, "inserted": 0}

    vs = get_vectorstore(target_kb)
    vs.add_documents(chunks)
    reset_kb_caches(target_kb)
    return {"entry_id": payload.id, "kb_id": target_kb, "deleted": deleted, "inserted": len(chunks)}
