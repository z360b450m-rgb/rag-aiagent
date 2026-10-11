# 查询服务

本次接入参考上游提交 `f6d613de9e4142a381bec890f5a3c41a9720be70`，沿用本地 `knowledge/processor/query_process/node` 目录及现有检索节点。

在项目根目录运行：

```powershell
& .\knowledge\.venv\Scripts\python.exe -m uvicorn knowledge.api.query_router:create_app --factory --host 127.0.0.1 --port 8001
```

打开 http://127.0.0.1:8001/chat.html 。查询服务独立使用 8001 端口，导入服务继续使用 8000。

模型、Milvus、Neo4j 和 MCP 继续使用 `knowledge/.env` 中已有配置。程序按固定路径加载该文件，系统环境变量优先。默认模型名称使用 `ITEM_MODEL`，未设置时使用 `MODEL`；两者均未设置时会明确提示配置缺失。对话历史还需要在该文件添加有效的 MongoDB 配置：

```dotenv
MONGO_URL=mongodb://127.0.0.1:27017
MONGO_DB_NAME=shopkeeper_brain
```

以上为本机 MongoDB 的示例，使用远程数据库时替换为实际地址。未配置或无法连接 MongoDB 时，问答仍可执行，但不会读取或保存历史，历史管理接口返回错误。

修改 `.env` 后需要重启服务，`uvicorn --reload` 默认只监视 Python 文件，不会自动重新加载 `.env`。

- `POST /query`：接收 `query`、可选 `session_id`、`is_stream`。
- 非流式返回 `message`、`session_id`、`answer`；失败返回 HTTP 500。
- 流式返回 `session_id`、`task_id`，再连接 `GET /stream/{task_id}`；事件包括 `ready`、`progress`、`delta`、`final`、`error`。
- `GET /history/{session_id}?limit=50`：按对话顺序返回最近的记录。
- `DELETE /history/{session_id}`：删除该会话的历史记录。

任务结果和 SSE 队列存储在当前进程内，请以单个 worker 启动。多进程部署需要先将这些状态迁移至共享存储。

离线集成验证（模型及数据库调用使用替身，不连接外部服务）：

```powershell
& .\knowledge\.venv\Scripts\python.exe -m unittest knowledge.test.test_env_config knowledge.test.test_query_integration knowledge.test.test_query_regressions -v
```
