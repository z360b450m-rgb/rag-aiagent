"""一次性数据迁移：把旧 collection 'rag_documents' 的内容搬到 'kb_notes'。

旧版本所有文档统一在一个 collection，多 KB 改造后默认错题库 collection_name=kb_notes。
执行：python migrate_to_kb.py
"""
from langchain_chroma import Chroma

from src.config import CHROMA_PERSIST_DIR, get_embeddings


OLD_COLLECTION = "rag_documents"
NEW_COLLECTION = "kb_notes"


def main():
    emb = get_embeddings()
    old = Chroma(
        collection_name=OLD_COLLECTION,
        embedding_function=emb,
        persist_directory=CHROMA_PERSIST_DIR,
    )
    try:
        raw = old.get()
    except Exception as e:
        print(f"[migrate] 旧 collection 读取失败（可能已迁移）: {e}")
        return

    docs = raw.get("documents") or []
    metas = raw.get("metadatas") or []
    ids = raw.get("ids") or []
    if not docs:
        print("[migrate] 旧 collection 为空，无需迁移")
        return

    print(f"[migrate] 旧 collection 共 {len(docs)} 条记录，准备搬到 {NEW_COLLECTION}")

    new = Chroma(
        collection_name=NEW_COLLECTION,
        embedding_function=emb,
        persist_directory=CHROMA_PERSIST_DIR,
    )

    new_metas = []
    for m in metas:
        m2 = dict(m or {})
        m2.setdefault("kb_id", "notes")
        new_metas.append(m2)

    new.add_texts(texts=docs, metadatas=new_metas, ids=ids)
    print(f"[migrate] 写入 {len(docs)} 条到 {NEW_COLLECTION}")

    # 清空旧 collection
    try:
        old.delete_collection()
        print(f"[migrate] 已删除旧 collection {OLD_COLLECTION}")
    except Exception as e:
        print(f"[migrate] 删旧 collection 失败: {e}")


if __name__ == "__main__":
    main()
