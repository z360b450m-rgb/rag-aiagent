# 两条导入流程

## 教学资料

`entry_node → PDF转MD（PDF时）→ Markdown图片处理 → 文档切分 → 原有主体识别 → BGE向量化 → 资料Milvus集合 → 原有知识图谱`

原有 PDF/MD 文件入口、上传接口继续使用。主体识别提示词已改为核心学习主题抽取，图谱提示词和白名单已支持学科、知识点、公式、解法和错因；节点字段与存储协议沿用原有实现。

## 个人错题

`entry_node → wrong_entry_node → wrong_entry_clean_node → 结构与证据 → 多视图/token检查 → 视图向量 → Milvus与Neo4j校验发布 → END`

当前错题导入已使用[错题语义索引 v2](wrong_entry_semantic_index.md)。以下旧切片描述用于说明历史 `wrong_entry_chunks` 的兼容格式；新入库改写独立视图集合及私有错题图，不再按字符拼接所有答案字段。

错题数据由 notes-app-clean 后端从 MySQL 读取并校验权限后提供。此项目不保存业务主数据、不直接连接 MySQL。已增加手动错题本入库与单题写入/删除接口，详见[错题本手动入库](notebook_ingestion.md)。

调用入口：

```python
from knowledge.processor.import_process.main_graph import run_wrong_entry_graph

result = run_wrong_entry_graph(
    user_id='当前登录用户ID',
    entries=[{
        'id': '错题ID',
        'user_id': '当前登录用户ID',
        'notebook_id': '错题本ID',
        'title': '一元一次方程',
        'subject': '数学',
        'question': '<p>解方程：2x + 1 = 5</p>',
        'wrong_answer': '<p>x = 3</p>',
        'correct_answer': '<p>x = 2</p>',
        'updated_at': 1791800000000,
    }],
    question_groups=[],
)
```

字段使用 MySQL 后端序列化后的 snake_case 名称；CTB 的 camelCase 数据不能直接传入。有 `group_id` 的题目必须同时传入对应题组，包含 `id`、`notebook_id`、`material`，避免公共材料漏入索引。调用方负责题组权限校验。

清洗和切分只产生检索副本，原始 HTML 不变；保留图片地址、关联错题、公式文本。图片未执行 OCR，绘图仍需通过原题查看。短题一题一块，长题切成多块，通过 `entry_id` 和 `part` 关联。

历史错题使用独立集合 `WRONG_ENTRIES_COLLECTION`（默认 `wrong_entry_chunks`），不混入资料集合。新入库使用 `WRONG_ENTRY_VIEWS_COLLECTION`（默认 `wrong_entry_views_v2`）与 `WE*` 图节点；双库校验后发布版本。单题与知识库删除先撤销可见性，再清理投影；旧集合保留兼容，历史题须重新执行入库才生成新语义视图。

后台任务可调用 `ImportFileService.run_wrong_entry_graph(task_id, user_id, entries, question_groups)`，与文件导入一样更新任务状态。

## 离线验证

```powershell
.\knowledge\.venv\Scripts\python.exe -m unittest knowledge.test.test_import_branches -v
```

测试使用模型和数据库替身，不写入实际数据库。
