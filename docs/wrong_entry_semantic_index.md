# 错题语义索引 v2

现有错题导入已接入独立语义分支，默认写入 `wrong_entry_views_v2` 与 Neo4j `WE*` 命名空间。旧 `wrong_entry_chunks` 不被自动重建或清空，尚未重建的题目可继续作为旧索引候选。

## 已实现

- 原题、材料、证据、任务结构、视图、题对关系和发布任务的 Pydantic 契约。
- HTML/公式/选项规范化，图片 URL 与题目链接 ID 留在元数据；stem/structure 不混入标准答案或个人作答。
- stem、structure 基础视图，以及有来源才生成的参考方法、材料证据、个人作答视图。
- 使用实际 tokenizer 对完整编码输入计数；按语义句、公式、选项分段。HTML表格保持含表头/单位的完整单元；超预算的大表须先形成带表头的行组或采用经验证的更大额度，当前实现会明确失败并保留旧发布版本，不静默截断或丢表头。
- BGE 编码显式传递 max_length；通过共享模型锁保护既有调用方。稀疏输出继续使用 BGE 词项权重。
- 按当前题讲解、同型、方法迁移、关联、材料兄弟题、同错因、查重分流；找其他题排除源题，源题结构作为查询。
- 每视图渠道题级聚合、跨渠道排名融合；当前发布 generation 在向量检索前过滤，避免旧行挤占候选。
- Neo4j 题/材料/证据/索引视图/来源声明投影和受控候选查询；题对声明保存状态与两端版本。
- 本地 SQLite WAL 发布清单，版本预留、失败记录、条件发布、重试复用、删除 tombstone、库级撤销。
- 数据库级写入认领防止同一任务被多个进程同时写入；接替未完成写入使用新 epoch/generation。编码产物须与准备阶段视图ID清单完全一致，缺任意视图不能发布。
- 材料修正会将该范围内已有兄弟题纳入同一批重投影，统一事务切换可见性；识别已发布旧材料回滚，支持带更新版本的有意还原。
- 新题级结果直接进入统一答案节点，不再交给旧切片 RRF/reranker 重新排序。

## 代码入口

```text
knowledge/schema/wrong_entry_semantic.py
knowledge/services/wrong_entry/
knowledge/repositories/wrong_entry_manifest.py
knowledge/repositories/wrong_entry_milvus.py
knowledge/repositories/wrong_entry_neo4j.py
```

导入分支：

```text
wrong_entry_node → wrong_entry_clean_node → wrong_entry_semantic_node
  → wrong_entry_views_node → wrong_entry_embed_node → wrong_entry_publish_node → END
```

查询分支：

```text
已有身份/范围解析 → wrong_entry_search
  → 语义检索、题级融合、关系候选 → answer_output
  → 仅旧切片时兼容既有RRF/rerank
```

继续使用 `POST /index/wrong-entry`，请求体和登录方式不变。写入返回的 `chunk_count` 现在表示本次发布的视图数；重复请求返回已有视图计数。重新执行原有的错题本入库操作，才会为历史题目创建新索引。

## 配置与部署

参见 `knowledge/.env.example`：

```dotenv
WRONG_ENTRY_VIEWS_COLLECTION=wrong_entry_views_v2
WRONG_ENTRY_TOKEN_LIMIT=512
WRONG_ENTRY_MANIFEST_PATH=
WRONG_ENTRY_SEMANTIC_LLM=false
WRONG_ENTRY_EMBEDDING_REVISION=local-v1
```

空 manifest 路径使用 `knowledge/temp_data/wrong_entry/manifest.sqlite3`。SQLite 来自标准库，无需增加依赖。API 与导入 worker 必须使用同一持久本地文件；容器需要挂载持久卷，备份应包含发布清单、Milvus 和 Neo4j 对应快照。不要丢弃清单后把远端旧数据当作当前版本；恢复时三者版本必须匹配。

SQLite 适用于当前单机服务的多线程/多进程，不提供跨主机协调。多主机部署要实现相同 manifest 接口，使用真正的共享事务存储。没有源系统单调事件版本时，本地序号仅仲裁本服务接收的任务；`updated_at` 用于拒绝已知旧来源，不能保证未到达过的外部快照绝对新鲜。版本化材料更新应携带材料 `updated_at`；有意回退已见旧内容必须提供更新的来源时间。

新库由实际运行索引操作时惰性创建，不在应用导入或本次代码修改时创建。Milvus 和 Neo4j 都是语义发布的必需投影；单库失败不发布新版本。已发布向量版本查询遇到图服务故障时允许返回候选，并说明图证据不可用。

超长不可拆选项/表格行/公式会给出 token 预算错误；可以修正源结构，或在验证内存/时延后调整 token limit，再重新入库。更换模型权重、tokenizer 或编码配置后更新 embedding revision，并显式重建；不同模型版本不会混检。

## 关系判定的实际能力

默认结构抽取是保守的领域规则；可设置 `WRONG_ENTRY_SEMANTIC_LLM=true` 启用带 schema 和逐字证据校验的 LLM 补充，失败回落规则候选。

当前只将共享材料、原题用户链接等确定来源关系标为 confirmed。语义同型/方法迁移/知识相关保持 candidate/uncertain；未建立人工校准集前，不用 cosine 或模型自信冒充概率。相同答案字母不会确认同错因。图像未被视觉模型核对时保留视觉缺证状态，本文本实现不宣称识别了图形规律。

第一版没有自动审核 UI、视觉编码器、后台恢复调度器或历史投影垃圾回收任务；失败任务可用相同入库请求重试，旧物理版本保留而不可见。以上不影响当前文本双视图、独立入图和版本可见性流程运行；不要把候选标签用于自动评分或学生能力结论。

## 验证

```powershell
.\knowledge\.venv\Scripts\python.exe -m unittest knowledge.test.test_wrong_entry_semantic knowledge.test.test_import_branches knowledge.test.test_notebook_index knowledge.test.test_query_branches -q
```

语义测试使用真实 SQLite 事务和隔离的模型/数据库适配器，覆盖 token 覆盖、材料干扰、跨材料候选、否定/错因边界、源版本、半成功、重试、删除、材料级联以及完整 LangGraph 接入。不会运行历史导入或写入实际 Milvus/Neo4j。

本地69题快照另经实际 BGE tokenizer 回放：324个视图，最大512 token，无处理失败。该结果只证明输入覆盖与分段可用，不是实际向量检索质量或教学效果的验证。

2026-10-15最终回归：255项通过，含47项新语义索引测试。全量检查另外发现两项既有阻塞：`test_import_logs_ui`所需Playwright未安装，`test_chat_page_is_served`引用的`knowledge/front/chat.html`已不存在；没有为此恢复用户删除的前端文件。12条新图谱语句在当前Neo4j通过EXPLAIN检查，没有执行写入。本次没有创建真实集合、入图或重建历史数据。
