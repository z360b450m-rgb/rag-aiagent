# RAG-AIAgent (DeepSeek 版)

基于 **LangGraph + DeepSeek + Chroma + BGE** 的中文 RAG Agent，
覆盖 路由 / Query 改写 / 混合检索 / 重排 / 文档评分 / 结构化输出 / SQLite 会话持久化 / FastAPI 流式接口。

## 目录结构

```
RAG-AIAgent/
├── app.py                # 命令行 demo 入口
├── requirements.txt
├── .env.example
├── data/                 # 放原始文档（.md/.txt）
│   └── sample.md
└── src/
    ├── config.py         # DeepSeek + Embedding 配置
    ├── state.py          # Pydantic / TypedDict 状态
    ├── ingest.py         # 文档加载 + 切分 + 入库
    ├── retrieval.py      # BM25 + 向量混合 + bge-reranker
    ├── nodes.py          # LangGraph 节点
    ├── graph.py          # 工作流装配 + SQLite checkpoint
    └── api.py            # FastAPI 接口
```

## 快速开始

```bash
# 1. 装依赖（推荐 Python 3.11+）
pip install -r requirements.txt

# 2. 配置 DeepSeek key
cp .env.example .env
# 编辑 .env 把 DEEPSEEK_API_KEY 改成你自己的

# 3. 把文档放到 data/，然后入库
python -m src.ingest --reset

# 4a. 跑 demo
python app.py

# 4b. 或起 API
uvicorn src.api:app --reload --port 8000
```

## API

- `POST /chat`  同步问答
  ```json
  { "question": "我们怎么解决长上下文问题？", "thread_id": "u123" }
  ```
- `POST /chat/stream`  SSE 流式（逐节点推送进度，末帧给完整结构化结果）
- `POST /ingest`  触发文档入库（生产环境记得加鉴权）
- `GET  /health`

## 关键设计

| 环节 | 实现 |
|---|---|
| 模型 | DeepSeek `deepseek-chat`（OpenAI 兼容接口，`ChatOpenAI` + `base_url`） |
| Embedding | 本地 `BAAI/bge-small-zh-v1.5` |
| 向量库 | Chroma 本地持久化 |
| 检索 | BM25 + 向量两路召回 → `BAAI/bge-reranker-base` CrossEncoder 重排 |
| 路由 | 小模型结构化输出 RAG vs Chat |
| Query 改写 | RAG 路径先把口语化问题改写成检索友好查询 |
| 文档评分 | LLM 逐条判定 `relevant` 过滤无关 chunk，全无效则降级闲聊 |
| 结构化输出 | `AgentResponse(answer, sources, confidence_score)` |
| 会话持久化 | `SqliteSaver` 写 `checkpoints.sqlite`，按 `thread_id` 恢复 |

## 后续可继续扩展

- LangSmith / OpenTelemetry tracing
- Ragas 自动评测
- Redis 语义缓存
- 多用户 / 多知识库分区
- DeepSeek `deepseek-reasoner` 用于深度推理场景的二级模型
