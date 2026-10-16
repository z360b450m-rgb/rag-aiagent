# 知识库简介和已入库错题管理

资料导入在图谱和向量写入完成后，使用现有模型生成40–80字的简介（最多200字），模型调用超时15秒且不自动重试。简介失败不改变入库结果。错题本批次完成后调用 `POST /knowledge/libraries/{id}/summary` 概括当前已发布题目；无内容变更的显式入库也会补充空简介。

自动简介可随入库内容更新；手写简介保持不变。写入时比较旧简介，防止模型生成期间覆盖用户的编辑。资料摘要样本保存在私有元数据中，过滤图片编码与地址后再提供给模型。

查询服务提供：

- `GET /knowledge/libraries/{id}/entries?q=&offset=0&limit=20`：已发布题目概要，最多每页50题。
- `GET /knowledge/libraries/{id}/entries/{notebook_id}/{entry_id}`：题干、选项、公共材料、答案和题图引用。
- `DELETE /knowledge/libraries/{id}/entries/{notebook_id}/{entry_id}`：撤销当前知识库中的题目可见性并清理对应向量和图谱。

业务后端对应路径为 `/api/knowledge/documents/{id}/entries...`，沿用登录令牌和知识库归属校验。删除与该来源错题本的显式入库互斥，远端确认成功后才更新本地成功清单；远端失败可重试。源题目和其他知识库不变。再次显式入库会重新添加移除的题目。

前端知识库卡片增加“查看错题”，支持搜索、分页、题目详情、单题移除确认和失败重试。列表读取已发布快照，不把已编辑但尚未重新入库的源题内容误当作知识库当前内容。

验证：`knowledge.test.test_library_contents`、`knowledge.test.test_persistent_library`、`knowledge.test.test_notebook_index`；业务后端 `tests.backend.test_notebook_index`、`tests.backend.test_knowledge_documents`；桌面及手机界面 `tests/e2e/test_library_entries.py`（需要Vite，默认5174端口）。
