# Shopkeeper Brain

基于 LangGraph 的商品知识库问答项目，支持文档导入、向量检索、知识图谱检索、联网搜索和流式回答。

本项目参考 [2019hzk/shopkeeper_brain](https://github.com/2019hzk/shopkeeper_brain)，保留本地目录结构和代码备注，并补充查询 API、历史记录及回归测试。详细对照见 [docs/upstream_comparison.md](docs/upstream_comparison.md)。

## 本地配置

在项目根目录执行：

```powershell
python -m venv knowledge/.venv
.\knowledge\.venv\Scripts\python.exe -m pip install -r knowledge/requirement.txt
Copy-Item knowledge/.env.example knowledge/.env
```

填写 `knowledge/.env` 中的模型、Milvus、Neo4j、MinIO、MongoDB 和 MCP 配置，以及本地 BGE 模型路径。实际密钥和运行生成的文件已由 `.gitignore` 排除。

## LangSmith 追踪

在本机 `knowledge/.env` 中设置以下配置，然后重启查询和导入服务：

```dotenv
LANGSMITH_TRACING=true
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_API_KEY=填写本机密钥
LANGSMITH_PROJECT=Agent_Study
```

环境变量优先于 `.env`。LangGraph 节点和 ChatOpenAI 调用会自动追踪，资料导入、资料库导入、错题索引和查询分别使用独立的运行名称；可按 metadata 中的 `task_id` 查找任务，查询还带有 `session_id`，用于在 LangSmith 中关联会话。配置方法见 [LangSmith 官方文档](https://docs.langchain.com/langsmith/trace-with-langgraph)。

上传前会递归遮盖凭据字段（包含 `stats_access_token`）、Bearer 文本和环境变量中已配置的密钥值，原始业务 state 保持不变。问题、回答、文档正文仍会记录，脱敏不等于个人信息匿名化。直接调用 OpenAI SDK 的图片摘要暂未单独包装，所在图节点的执行仍可追踪。设置 `LANGSMITH_TRACING=false` 并重启服务可关闭追踪。

离线验证：

```powershell
$env:LANGSMITH_TRACING='false'
.\knowledge\.venv\Scripts\python.exe -m unittest knowledge.test.test_tracing knowledge.test.test_env_config -v
Remove-Item Env:LANGSMITH_TRACING
```

## 启动查询服务

```powershell
.\knowledge\.venv\Scripts\python.exe -m uvicorn knowledge.api.query_router:create_app --factory --host 127.0.0.1 --port 8001 --reload
```

打开 [聊天页面](http://127.0.0.1:8001/chat.html)。接口与历史配置见 [docs/query_service.md](docs/query_service.md)。

## 启动导入服务

```powershell
.\knowledge\.venv\Scripts\python.exe -m uvicorn knowledge.api.import_router:create_app --factory --host 127.0.0.1 --port 8000 --reload
```

打开该服务的 `/import` 页面。若 8000 已被错题本后端占用，将上述端口改为 8002，访问 `http://127.0.0.1:8002/import`。页面使用当前服务地址上传和查询状态。

导入页面按文件展示节点状态和详细日志，包括节点开始/完成、步骤、MinerU 输出、警告和失败原因；支持日志级别筛选与跟随最新日志。向上滚动阅读时自动暂停跟随，网络短暂中断时自动重连。

`GET /status/{task_id}?after=0` 保留原有 `status`、`done_list`、`running_list`，增加 `logs`、`log_cursor`、`has_more_logs`、`logs_truncated` 和 `error`。后续请求传入上次 `log_cursor`，每次最多返回 200 条；任务结束后仍可读取剩余日志。日志按任务隔离，包含 `id`、UTC `timestamp`、`node`、`level`、`logger`、`message`，页面显示北京时间。

任务与日志沿用单进程内存存储，导入服务请使用单 worker。日志最多保留最近 100 个任务、每个任务最近 2000 条；服务重启后需重新导入。

日志功能离线回归：

```powershell
.\knowledge\.venv\Scripts\python.exe -m unittest knowledge.test.test_import_logs knowledge.test.test_import_branches -v
# 在已安装 Playwright 的 Python 环境中执行页面验证：
python knowledge/test/test_import_logs_ui.py
```

## 离线测试

```powershell
.\knowledge\.venv\Scripts\python.exe -m unittest knowledge.test.test_env_config knowledge.test.test_query_integration knowledge.test.test_query_regressions -v
```

以上测试使用模型和数据库替身，不连接外部服务。其他手工导入测试需要相应的真实服务。
