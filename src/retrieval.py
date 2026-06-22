"""混合检索：Chroma 向量召回 + BM25 关键词召回 -> bge-reranker 重排。

支持多知识库：每个 kb_id 对应一个独立 Chroma collection + 独立 BM25 索引。
"""
from functools import lru_cache
from typing import List

from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

from src.config import (
    CHROMA_PERSIST_DIR,
    RECALL_TOP_K,
    RERANK_TOP_K,
    RERANKER_MODEL,
    get_embeddings,
)
from src.kb import collection_name, resolve_kb_id


@lru_cache(maxsize=16)
def get_vectorstore(kb_id: str) -> Chroma:
    return Chroma(
        collection_name=collection_name(kb_id),
        embedding_function=get_embeddings(),
        persist_directory=CHROMA_PERSIST_DIR,
    )


@lru_cache(maxsize=1)
def _get_reranker():
    """延迟加载 CrossEncoder；模型不可用时返回 None，上层自动降级。"""
    try:
        from sentence_transformers import CrossEncoder
        return CrossEncoder(RERANKER_MODEL)
    except Exception as e:
        print(f"    [Reranker] 模型加载失败，降级为向量相似度排序: {e}")
        return None


def _load_all_docs_for_bm25(kb_id: str) -> List[Document]:
    vs = get_vectorstore(kb_id)
    raw = vs.get()
    return [
        Document(page_content=txt, metadata=meta or {})
        for txt, meta in zip(raw.get("documents", []), raw.get("metadatas", []))
    ]


@lru_cache(maxsize=16)
def get_bm25(kb_id: str) -> BM25Retriever:
    docs = _load_all_docs_for_bm25(kb_id)
    if not docs:
        return None
    retriever = BM25Retriever.from_documents(docs)
    retriever.k = RECALL_TOP_K
    return retriever


def reset_kb_caches(kb_id: str) -> None:
    """KB 数据有变更后清缓存，下次查询自动重建。"""
    get_vectorstore.cache_clear()
    get_bm25.cache_clear()


def drop_kb_collection(kb_id: str) -> None:
    """删除某 KB 的 Chroma collection 数据。"""
    try:
        vs = get_vectorstore(kb_id)
        vs.delete_collection()
    except Exception as e:
        print(f"    [drop] collection {kb_id} 删除失败（可能不存在）: {e}")
    finally:
        reset_kb_caches(kb_id)


def hybrid_recall(query: str, kb_id: str, top_k: int = RECALL_TOP_K) -> List[Document]:
    """向量 + BM25 两路召回，按文本去重。"""
    kb_id = resolve_kb_id(kb_id)
    vs = get_vectorstore(kb_id)
    seen = set()
    merged: List[Document] = []

    for doc in vs.similarity_search(query, k=top_k):
        key = doc.page_content
        if key not in seen:
            seen.add(key)
            merged.append(doc)

    bm25 = get_bm25(kb_id)
    if bm25 is not None:
        for doc in bm25.invoke(query):
            key = doc.page_content
            if key not in seen:
                seen.add(key)
                merged.append(doc)

    return merged


def rerank(query: str, docs: List[Document], top_k: int = RERANK_TOP_K) -> List[Document]:
    if not docs:
        return []
    reranker = _get_reranker()
    if reranker is None:
        return docs[:top_k]
    pairs = [(query, d.page_content) for d in docs]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
    return [d for _, d in ranked[:top_k]]


def search(query: str, kb_id: str = "", top_k: int = RERANK_TOP_K) -> List[str]:
    kb_id = resolve_kb_id(kb_id)
    recalled = hybrid_recall(query, kb_id=kb_id, top_k=RECALL_TOP_K)
    if not recalled:
        return []
    top = rerank(query, recalled, top_k=top_k)
    return [d.page_content for d in top]
