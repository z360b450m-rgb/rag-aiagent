"""文档入库：扫 data/<kb_id>/ 下文本文件 -> 切分 -> 写入对应 KB 的 Chroma collection。

用法:
    python -m src.ingest               # 扫 data/<每个已注册 KB>/
    python -m src.ingest --kb notes    # 只入 notes 库
    python -m src.ingest --reset       # 入库前清空目标库
"""
import argparse
from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import DATA_DIR
from src.kb import kb_data_dir, list_kbs, resolve_kb_id
from src.retrieval import drop_kb_collection, get_vectorstore, reset_kb_caches


TEXT_SUFFIXES = {".md", ".txt", ".markdown"}
PDF_SUFFIXES = {".pdf"}
SUPPORTED_SUFFIXES = TEXT_SUFFIXES | PDF_SUFFIXES


def _load_pdf(path: Path, root: Path) -> List[Document]:
    """按页加载 PDF，每页作为一个 Document，便于定位来源页码。"""
    try:
        from pypdf import PdfReader
    except ImportError:
        print(f"[ingest] 缺少 pypdf 依赖，跳过 {path.name}。请 pip install pypdf")
        return []

    try:
        reader = PdfReader(str(path))
    except Exception as e:
        print(f"[ingest] PDF 读取失败 {path.name}: {e}")
        return []

    rel = str(path.relative_to(root))
    docs: List[Document] = []
    for i, page in enumerate(reader.pages):
        try:
            text = page.extract_text() or ""
        except Exception as e:
            print(f"[ingest]   {rel} 第{i+1}页解析失败: {e}")
            continue
        if text.strip():
            docs.append(Document(
                page_content=text,
                metadata={"source": rel, "page": i + 1},
            ))
    print(f"[ingest]   PDF {rel}: 提取 {len(docs)}/{len(reader.pages)} 页有效文本")
    return docs


def load_documents(data_dir: str) -> List[Document]:
    docs: List[Document] = []
    root = Path(data_dir)
    if not root.exists():
        print(f"[ingest] 数据目录 {data_dir} 不存在，跳过加载")
        return docs

    for path in root.rglob("*"):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix in TEXT_SUFFIXES:
            text = path.read_text(encoding="utf-8", errors="ignore")
            if text.strip():
                docs.append(Document(
                    page_content=text,
                    metadata={"source": str(path.relative_to(root))},
                ))
        elif suffix in PDF_SUFFIXES:
            docs.extend(_load_pdf(path, root))

    print(f"[ingest] 从 {data_dir} 加载 {len(docs)} 个文档片段")
    return docs


def split_documents(docs: List[Document]) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=80,
        separators=["\n\n", "\n", "。", "！", "？", "; ", ", ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    print(f"[ingest] 切分得到 {len(chunks)} 个 chunk")
    return chunks


def ingest_kb(kb_id: str, reset: bool = False) -> int:
    """把 data/<kb_id>/ 下所有文档入到该 KB 的 collection。"""
    kb_id = resolve_kb_id(kb_id)
    data_dir = kb_data_dir(kb_id)

    docs = load_documents(data_dir)
    if not docs and not reset:
        print(f"[ingest][{kb_id}] 无可入库的文档")
        return 0

    if reset:
        drop_kb_collection(kb_id)
        print(f"[ingest][{kb_id}] 已清空旧 collection")

    if not docs:
        return 0

    chunks = split_documents(docs)
    for c in chunks:
        c.metadata = {**(c.metadata or {}), "kb_id": kb_id}

    vs = get_vectorstore(kb_id)
    vs.add_documents(chunks)
    reset_kb_caches(kb_id)
    print(f"[ingest][{kb_id}] 写入 {len(chunks)} chunk 完成")
    return len(chunks)


def ingest_all(reset: bool = False) -> dict:
    """扫所有已注册的 KB，各自入库。"""
    summary = {}
    for kb in list_kbs():
        summary[kb.id] = ingest_kb(kb.id, reset=reset)
    return summary


# 兼容：保留旧 ingest() 名称，默认进 notes 库
def ingest(data_dir: str = DATA_DIR, reset: bool = False) -> int:
    """旧入口：data_dir 已被新逻辑忽略，按 KB 数据目录入库到 notes。"""
    _ = data_dir
    return ingest_kb("notes", reset=reset)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--kb", default=None, help="只入这个 KB；省略则入所有 KB")
    parser.add_argument("--reset", action="store_true", help="入库前清空目标 KB collection")
    args = parser.parse_args()
    if args.kb:
        ingest_kb(args.kb, reset=args.reset)
    else:
        print(ingest_all(reset=args.reset))
