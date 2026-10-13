# 学习查询分支

统一入口读取 MongoDB 历史和上轮已确认任务范围，经过 `RequestParseNode` → `ScopeResolveNode` → `DispatchNode` 后进入业务分支。旧 `IntentRouterNode` 不再用于主图。

采用 [LangChain Stateful Router](https://docs.langchain.com/oss/python/langchain/multi-agent/router) 的会话上下文管理模式，并参考 [LangGraph结构化路由](https://docs.langchain.com/oss/python/langgraph/workflows-agents)。上述前置节点是针对本项目的实现。

`RequestParseNode` 使用JSON模式和Pydantic结构校验，提取操作（普通交流、搜索、讲解、概览、统计或业务列表）、对象（通用知识、个人错题或资料）、错题本名称、完整查询和追问信息。模型不输出用户、知识库、错题本或题目ID。非法输出重试一次，仍失败则返回澄清。

本轮原话独立放在模型输入最后，并优先于背景；历史最多6条，每条最多600字。含糊的操作先澄清，例如讨论某错题本期间提到“数据库中长文本怎么办”；明确的新任务（例如询问MySQL字段类型）进入普通聊天。

`ScopeResolveNode` 调用固定业务服务 `/api/knowledge/notebooks`，用已验证JWT获取当前用户目录和手动入库清单，按明确名称、当前选择和追问上下文定位范围。同名需要消歧；未入库或不匹配时直接提示，不切换到资料或聊天。RAG按有成功索引的知识库及错题本过滤；统计仍使用原始业务数据。

`DispatchNode` 是唯一的业务分流点。后续 `RetrievalRouterNode` 只使用已确定的 `search_scope`，不再通过关键词二次猜测集合。已有范围错误或澄清答案直接进入统一输出。

助手消息保存独立的 `task_context`（已校验名称、知识库/错题本ID、唯一确定的题目ID），下轮读取最新任务上下文。新话题写入空上下文以结束旧任务；多题检索结果不自动选一题。前端选择与明确名称冲突时不会绕过当前选择。凭证不进入该上下文。

- `chat`：Chat 提示词 → LLM → 统一输出。普通对话不访问搜索节点。
- `rag`：选择教学资料或个人错题检索 → RRF → 精排 → 回答 → 统一输出。
- `stats`：提取固定筛选条件 → 错题后端的MySQL只读统计 → LLM流式整理 → 统一输出。

教学资料沿用主题确认后的四路并行检索：向量、HyDE、知识图谱和网络搜索。个人错题走独立 `WRONG_ENTRIES_COLLECTION` 集合，强制按 `user_id` 过滤；传入当前题目的 `id` 时，再按 `entry_id` 过滤。两类检索当前择一执行，不混合搜索。

`search_scope` 为 `document` 或 `wrong_entry`，由统一分流节点根据解析后的对象设置。错题检索支持程序解析得到的 `notebook_ids`，并同时保留用户、知识库和当前题目的过滤。

内部调用例子：

```python
from knowledge.processor.query_process.main_graph import test_run_query

result = test_run_query(
    query='这道题为什么错？',
    session_id='会话ID',
    user_id='业务后端验证后的用户ID',
    current_question={'id': '错题ID'},
    search_scope='wrong_entry',
)
```

也可通过 `QueryService.run_query_graph(..., user_id=..., current_question=..., search_scope=...)` 传入可信上下文。`user_id` 必须由登录后端提供，不能采用前端自行填写的身份。

`notes-app-clean` 的登录查询适配器会转发 `Authorization`，统计节点调用固定的 `NOTES_API_URL`（默认 `http://127.0.0.1:8000`）下 `/api/review-agent/stats`。错题后端重新验证JWT，以登录用户限定每条查询，不接受请求或模型指定 `user_id`、SQL或服务地址。凭证仅用于内存转发，不进入提示词、历史或SSE。

统计支持学科、标签、错题本、题目标题/题干关键词、日期范围，返回数量、分布、日期趋势、上一相邻时段比较、错题或复习记录列表。错题日期按收录时间；复习统计按作答时间；时区为北京时间，日期范围左闭右开。正确率的分母仅包含有明确对错的复习记录，无记录返回null。标签未标注时不能推断知识点；数据库没有考试成绩字段，不回答考试实际错题次数。列表最多50条，分布最多100类，趋势最多最近180个有记录日期，返回相应限制信息。

所有带 `Authorization` 的查询均调用业务登录服务验证JWT，并传入同一个 `user_id`，与是否选择知识库无关。查询传入 `kb_ids` 时，还要求登录并限定错题检索范围。内部调用也可直接传入可信身份。虚拟机部署时，将 `NOTES_API_URL` 配置为虚拟机能访问的错题后端地址。

各分支统一由 `AnswerOutputNode` 保存两条历史记录并发送 FINAL；Chat 的 LLM 不重复生成。带用户身份的 MongoDB 消息按用户与会话读取；无用户身份的旧接口仅操作没有用户字段的旧记录。

`GET /history/{session_id}` 与 `DELETE /history/{session_id}` 同样验证登录身份并限定用户。旧 notes 会话在当前账号首次读取或清空时补充 `user_id`，只处理会话名严格符合 `notes-{当前用户ID的SHA256}-{UUID}` 的匿名记录；不认领其他账号或任意匿名会话。切换知识库选择不会切换历史身份。

历史节点读取最近10条消息，普通聊天提示词最多使用其中最近6条，并受文本长度限制。模型可以回顾本次提供的上下文，但不能声称能够查看其他会话或全部历史记录。

## 流式处理说明

请求 `is_stream=true` 时，SSE 除了 `progress`、`delta`、`final`，还会发送独立的 `summary` 事件：

聊天页面默认勾选流式输出，`/query` 不传 `is_stream` 时也默认开启；显式传 `false` 可以使用完整答案响应。

```json
{"node": "retrieval_router_node", "phase": "done", "text": "已选择个人错题检索，结果仅限当前用户。"}
```

处理说明根据实际节点、路由和精排结果数量生成，不输出模型内部思考、原始分类解释或提示词。前端在阶段进度中独立显示“处理说明”，答案继续由 `delta` 更新。完成或失败后说明随进度折叠保留，不写入聊天答案或MongoDB消息正文。
