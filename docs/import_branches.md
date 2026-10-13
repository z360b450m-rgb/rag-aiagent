# 两条导入流程

## 教学资料

`entry_node → PDF转MD（PDF时）→ Markdown图片处理 → 文档切分 → 原有主体识别 → BGE向量化 → 资料Milvus集合 → 原有知识图谱`

原有 PDF/MD 文件入口、上传接口继续使用。主体识别提示词已改为核心学习主题抽取，图谱提示词和白名单已支持学科、知识点、公式、解法和错因；节点字段与存储协议沿用原有实现。

## 个人错题

`entry_node → wrong_entry_node → wrong_entry_clean_node → wrong_entry_split_node → BGE向量化 → 错题Milvus集合 → END`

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

错题使用独立集合 `WRONG_ENTRIES_COLLECTION`（默认 `wrong_entry_chunks`），不混入原资料检索集合。每块保留 `source_type`、`user_id`、`kb_id`、`entry_id`、`notebook_id`、`group_id`、`subject`、`updated_at`、`content_hash`。写入成功后按用户、知识库和错题本清理该题旧切片。删除通过下一次手动执行对比清单处理；查询侧已支持按选中的知识库限定范围。错题分支的知识图谱入库尚未接入。

后台任务可调用 `ImportFileService.run_wrong_entry_graph(task_id, user_id, entries, question_groups)`，与文件导入一样更新任务状态。

## 离线验证

```powershell
.\knowledge\.venv\Scripts\python.exe -m unittest knowledge.test.test_import_branches -v
```

测试使用模型和数据库替身，不写入实际数据库。
