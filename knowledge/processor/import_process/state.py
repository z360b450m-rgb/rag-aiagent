"""

导入流程状态类型定义



定义完整的状态结构和辅助函数

"""

from typing import TypedDict, List, Dict, Any, Optional

import copy


class ImportGraphState(TypedDict, total=False):


    """

    导入流程图状态



    包含整个导入流程中传递的所有数据

    """

    # ==================== 任务标识 ====================

    # 任务 ID，用于任务追踪(web交互的时候用到，实时看到节点的处理日志)
    task_id: str  # 任务 ID，用于任务追踪(web交互的时候用到,实时看到节点的处理日志)

    source_type: str  # document：教学资料；wrong_entry：个人错题
    user_id: str  # 由业务后端传入的当前用户 ID
    kb_id: str  # 手动入库的目标知识库
    persistent_document: bool
    storage_prefix: str
    source_object: str
    graph_stats: dict
    resume_graph: bool
    entries: List[Dict[str, Any]]  # MySQL 错题接口返回的结构化数据
    question_groups: List[Dict[str, Any]]  # 题组及公共材料
    cleaned_entries: List[Dict[str, Any]]  # 清洗后的检索副本
    publication_jobs: list  # 单调版本预留及材料依赖快照
    semantic_views: list  # 已通过token覆盖检查的视图
    embedded_views: list  # 独立语义视图向量，不写旧错题集合
    publication_result: dict  # 双库校验与条件发布结果

    # ==================== 控制标志 ====================

    is_md_read_enabled: bool  # 是否启用 MD 读取

    is_pdf_read_enabled: bool  # 是否启用 PDF 读取

    # ==================== 路径信息 ====================

    import_file_path: str  # 导入文件路径

    file_dir: str  # 导入(出)文件目录

    pdf_path: str  # PDF 文件路径

    md_path: str  # 转换后Markdown 文件路径

    # ==================== 文件信息 ====================

    file_title: str  # 文件标题（不含扩展名）

    # 识别出的商品/产品名称(方便程序员用)
    item_name: str  # 识别出的商品/产品名称

    # ==================== 处理中间数据 ====================

    md_content: str  # Markdown 文档内容

    chunks: List  # 文档切片列表

    # ==================== 默认状态 ====================


GRAPH_DEFAULT_STATE: ImportGraphState = {

    "task_id": "",

    "source_type": "document",
    "user_id": "",
    "kb_id": "",
    "persistent_document": False,
    "storage_prefix": "",
    "source_object": "",
    "graph_stats": {},
    "resume_graph": False,
    "entries": [],
    "question_groups": [],
    "cleaned_entries": [],
    "publication_jobs": [],
    "semantic_views": [],
    "embedded_views": [],
    "publication_result": {},

    "is_pdf_read_enabled": False,

    "is_md_read_enabled": False,

    "file_dir": "",

    "import_file_path": "",

    "pdf_path": "",

    "md_path": "",

    "file_title": "",

    "md_content": "",

    "chunks": [],

    "item_name": "",

}


def create_default_state(**overrides) -> ImportGraphState:
    """
    创建默认状态，支持覆盖

    Args:
        **overrides: 要覆盖的字段

    Returns:
        新的状态实例

    Examples:
        >>> state = create_default_state(task_id="task_001", local_file_path="doc.pdf")
    """
    state = copy.deepcopy(GRAPH_DEFAULT_STATE)
    state.update(overrides)
    return state


def get_default_state() -> ImportGraphState:
    """
    获取默认状态副本

    Returns:
        状态副本（避免全局污染）
    """
    return copy.deepcopy(GRAPH_DEFAULT_STATE)
