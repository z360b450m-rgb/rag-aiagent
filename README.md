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

## 启动查询服务

```powershell
.\knowledge\.venv\Scripts\python.exe -m uvicorn knowledge.api.query_router:create_app --factory --host 127.0.0.1 --port 8001 --reload
```

打开 [聊天页面](http://127.0.0.1:8001/chat.html)。接口与历史配置见 [docs/query_service.md](docs/query_service.md)。

## 启动导入服务

```powershell
.\knowledge\.venv\Scripts\python.exe -m uvicorn knowledge.api.import_router:create_app --factory --host 127.0.0.1 --port 8000 --reload
```

## 离线测试

```powershell
.\knowledge\.venv\Scripts\python.exe -m unittest knowledge.test.test_env_config knowledge.test.test_query_integration knowledge.test.test_query_regressions -v
```

以上测试使用模型和数据库替身，不连接外部服务。其他手工导入测试需要相应的真实服务。
