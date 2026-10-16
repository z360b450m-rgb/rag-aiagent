# 聊天标题自动生成

错题本前端在成功完成 3 轮问答后请求一次标题。失败或中断的回复不计数，重试成功后计为一轮。标题生成不阻塞聊天；失败保留首条消息标题，在后续成功回复后重试。生成成功后永久保留状态，刷新和继续聊天不会再次自动命名。手动重命名会停止并取消自动命名。

调用链：`POST /api/review-agent/history/{session_id}/title`（错题本业务后端）→ `POST /chat-title`（查询服务）。业务后端沿用聊天的账号会话命名空间并转发登录令牌；查询服务重新验证身份，仅从该账号的服务端历史读取完整问答，不接受浏览器提供的对话快照或用户身份。

模型使用现有配置，概括前三轮完整问答，输出 1–32 字的单行标题。模型调用最多等待 15 秒且不自动重试。浏览器保存 `titleSource`（`initial`、`generated`、`manual`），保护手动名称、已删除对话和切换后的其他会话。旧记录中与首条消息前 32 字不同的标题按手动名称保留。

验证：

```powershell
.\knowledge\.venv\Scripts\python.exe -m unittest knowledge.test.test_chat_title knowledge.test.test_history_identity -v
# 在错题本项目中执行：
.\.venv\Scripts\python.exe -m unittest tests.backend.test_review_agent -v
# 需要 Vite 运行于 5174（可用 TITLE_TEST_URL 覆盖）：
.\.venv\Scripts\python.exe tests/e2e/test_agent_chat_title.py
```
