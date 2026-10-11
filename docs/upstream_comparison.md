# 上游对照记录

对照日期：2026-10-11。

参考仓库：[2019hzk/shopkeeper_brain](https://github.com/2019hzk/shopkeeper_brain)。检查时默认分支 `master` 的最新提交为 [`f6d613de9e4142a381bec890f5a3c41a9720be70`](https://github.com/2019hzk/shopkeeper_brain/commit/f6d613de9e4142a381bec890f5a3c41a9720be70)。

## 本次修正

| 位置 | 发现的差异 | 本地处理 |
| --- | --- | --- |
| 商品确认节点 `_match_vector()` | 本地检查向量结果后访问检索结果；上游检查检索结果 | 修正判断，并在检索返回 `None` 时给出明确的数据库错误提示 |
| 商品确认节点集合名称 | 上游写死 `kb_item_names_v2`，本地导入配置使用 `item_name_collection` | 查询改为读取 `ITEM_NAME_COLLECTION` |
| 商品确认节点 `match_align_filter()` | 本地漏掉多个确认商品的分数差过滤调用 | 补齐上游过滤逻辑 |
| 向量检索节点 | 本地传入整批稀疏向量，上游取当前问题的第一个向量 | 补上 `[0]` |
| BGE-M3 工具 | 本地 FP16 判断误写为 `ture`，稀疏权重没有转成 Python 列表 | 按上游修正 `true` 和 `.tolist()` |
| Milvus 工具 | 上游向 `WeightedRanker` 传 `norm_score`，本地安装版本的签名是 `(*nums)` | 保留可用的位置权重调用，补注释说明 SDK 差异 |

只读检查实际 Milvus 后确认：配置集合 `item_name_collection` 存在，原先查询的 `kb_item_names_v2` 不存在。配置集合包含 `pk`、`file_title`、`item_name`、`dense_vector` 和 `sparse_vector`，稠密索引使用 COSINE，稀疏索引使用 IP。本次检查没有修改数据库。

## 注释补齐

核对了本地与上游能对应的 61 个 Python 文件，覆盖导入、查询、服务、API、Schema、工具、提示词及现有对应测试文件。上游的 `#` 步骤备注、算法说明、字段说明和注释掉的测试示例均已补入相应位置，保留本地已有备注。

注释覆盖检查忽略空白差异，并适配以下名称映射：

| 上游名称 | 本地名称 |
| --- | --- |
| `query_process/nodes` | `query_process/node` |
| `hyde_search_node.py` | `hybd_search_node.py` |
| `get_beg_m3_embedding_model` | `get_bge_m3_embedding_model` |
| `import_file_service.py` | `import_file_services.py` |
| `document_split_node.py` | `document_spliter_node.py` |

核对结果：上述 61 个对应文件中，上游 `#` 注释无遗漏。此项检查针对注释，不表示全部实现与上游完全相同；本地保留了前次接入时的错误处理、历史时间排序、SSE 结束处理和并行分支状态隔离。

## 验证

- 61 个对应 Python 文件语法解析通过；批量补注释时检查了 AST，确保注释同步本身没有改变执行逻辑。
- 19 项离线集成及回归测试通过，覆盖 HTTP/SSE、完整查询图、历史记录，以及本次发现的空检索结果、集合配置、多商品过滤、稀疏向量和 FP16 配置问题。
- 实际 Milvus 集合及索引元数据只读检查通过。
- 本次没有运行实际模型问答；完整问答效果仍需启动服务后验证。

运行测试：

```powershell
& .\knowledge\.venv\Scripts\python.exe -m unittest knowledge.test.test_query_integration knowledge.test.test_query_regressions -v
```
