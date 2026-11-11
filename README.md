# 错题本智能学习助手

基于 FastAPI 和 LangGraph 的学习 Agent，面向学生的错题整理和复习场景。它对接错题本业务后端，支持错题检索、题目讲解、学习统计、复习规划和 AI 判卷，也可以基于导入的教学资料回答知识点问题。

## 核心功能

- **错题入库与检索**　将题干、解题结构和参考方法等编码为独立检索视图，在用户和错题本范围内结合 BGE-M3 稠密／稀疏向量与 Neo4j 关系候选，按题目融合排序。SQLite 发布清单控制索引版本的可见性。
- **题目讲解与知识点学习**　结合当前题目、作答和会话上下文生成讲解，支持查找关联题和检索教学资料。
- **学习统计与复习规划**　从业务后端读取学习记录，按复习风险、教学重要性和时间预算安排复习。
- **AI 判卷**　分别判断答案正误和解题理由是否成立，并校验引用的作答与参考材料原文。缺少关键理由时提示补充，证据不足时保留待核对状态。

## Agent 工作流

查询服务先从 MongoDB 恢复会话检查点和滚动摘要，再解析本轮请求、校验数据范围，由 LangGraph 路由到对话、检索、统计或复习分支。复习过程中可以按上一轮的题目序号继续追问。FastAPI 通过 SSE 返回处理进度和回答。

- [查询分支与会话管理](docs/query_branches.md)
- [错题语义索引](docs/wrong_entry_semantic_index.md)
- [复习计划](docs/review_planning.md)与 [AI 判卷](docs/review_grading.md)

智能检索模块参考 [2019hzk/shopkeeper_brain](https://github.com/2019hzk/shopkeeper_brain)，并围绕错题本业务扩展查询 API、语义索引、复习流程、会话记忆及回归测试。具体差异见 [上游对照记录](docs/upstream_comparison.md)。

项目展示名称统一为“错题本智能学习助手”。现有代码目录、接口路径和 `MONGO_DB_NAME=shopkeeper_brain` 等存储配置沿用已有标识，使用现有环境时无需因名称调整迁移数据。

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

打开 [查询接口文档](http://127.0.0.1:8001/docs)。错题本交互由配套业务前端调用这些接口；仓库保留了 `/chat.html` 路由，但当前未提供对应的聊天静态文件。接口与历史配置见 [docs/query_service.md](docs/query_service.md)。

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
