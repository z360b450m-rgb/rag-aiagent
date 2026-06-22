"""统一配置：环境变量、DeepSeek LLM、Embedding、路径常量。"""
import os
from functools import lru_cache
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()


# ---------- 环境变量 ----------
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
DEEPSEEK_CHAT_MODEL = os.getenv("DEEPSEEK_CHAT_MODEL", "deepseek-chat")
DEEPSEEK_REASONER_MODEL = os.getenv("DEEPSEEK_REASONER_MODEL", "deepseek-reasoner")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base")

CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "rag_documents")
SQLITE_CHECKPOINT_PATH = os.getenv("SQLITE_CHECKPOINT_PATH", "./checkpoints.sqlite")
DATA_DIR = os.getenv("DATA_DIR", "./data")

RECALL_TOP_K = int(os.getenv("RECALL_TOP_K", "10"))
RERANK_TOP_K = int(os.getenv("RERANK_TOP_K", "4"))

API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))


def _check_key():
    if not DEEPSEEK_API_KEY:
        raise RuntimeError(
            "未检测到 DEEPSEEK_API_KEY，请复制 .env.example 为 .env 并填入密钥"
        )


# ---------- LLM 工厂 ----------
def make_deepseek_llm(model: str = None, temperature: float = 0, streaming: bool = False) -> ChatOpenAI:
    """用 OpenAI 兼容接口接 DeepSeek。"""
    _check_key()
    return ChatOpenAI(
        model=model or DEEPSEEK_CHAT_MODEL,
        api_key=DEEPSEEK_API_KEY,
        base_url=DEEPSEEK_BASE_URL,
        temperature=temperature,
        streaming=streaming,
        timeout=60,
        max_retries=2,
    )


@lru_cache(maxsize=1)
def get_router_llm() -> ChatOpenAI:
    """路由/评分用小温度低消耗模型。"""
    return make_deepseek_llm(model=DEEPSEEK_CHAT_MODEL, temperature=0)


@lru_cache(maxsize=1)
def get_rag_llm() -> ChatOpenAI:
    """RAG 生成主力。"""
    return make_deepseek_llm(model=DEEPSEEK_CHAT_MODEL, temperature=0.1)


# ---------- Embedding ----------
@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    """本地中文 embedding，首次会自动下载到 HF 缓存目录。"""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
