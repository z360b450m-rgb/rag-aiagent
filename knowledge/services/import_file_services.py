from knowledge.core.env import load_project_env
from knowledge.core.tracing import graph_trace_config

from knowledge.processor.import_process.main_graph import kb_import__graph_app
from knowledge.processor.import_process.state import ImportGraphState, create_default_state

load_project_env()

import os.path,uuid
import shutil
import logging
from datetime import datetime
from fastapi import UploadFile, HTTPException


from knowledge.core.paths import get_local_base_dir
from knowledge.services.task_service import TaskService
from knowledge.utils.minio_util import get_minio_client
from knowledge.utils.import_log_util import import_log_context, append_import_log
from knowledge.utils.task_util import set_task_result

logger = logging.getLogger('import.upload_file')
logger.setLevel(logging.INFO)


class ImportFileService:
    """

    文件导入的业务员

    1.保存上传文件到本地
    2.保存上传文件到MinIO
    3.运行图谱的所有节点
    """

    def __init__(self, task_service: TaskService):
        self._task_service = task_service

    def get_data_dir(self)->str:
        return os.path.join(get_local_base_dir(), datetime.now().strftime('%Y%m%d'))

    def save_upload_file_to_local(self, file: UploadFile, file_dir: str):
        """
        将上传的文件保存到本地
        Args:
            file: 上传的文件
            file_dir: 文件的归档目录

        Returns:

        """

        #1.确保归档目录存在
        os.makedirs(file_dir,exist_ok=True)

        #2.构建上传文件的完整的path
        import_file_path = os.path.join(file_dir, file.filename)

        #3.写入(批量的写入shutil.copyfileobj(file.file,f))
        with open(import_file_path,'wb') as f:
            shutil.copyfileobj(file.file, f)

        # 4. 返回导入文件的path
        return import_file_path

    def save_upload_file_to_minio(self, import_file_path: str, file: UploadFile):
        # 1. 获取minio客户端
        minio_client = get_minio_client()

        # 2. 判断minio客户端是否存在
        if not minio_client:
            raise HTTPException(status_code=500, detail="MinIO 服务不可用")

        # 3. 构建Minio客户端对象名（归档文件）
        minio_object_name = f"origin_files/{datetime.now().strftime('%Y%d%m')}/{file.filename}"

        # 4. 获取桶名
        bucket_name = os.getenv("MINIO_BUCKET_NAME")
        # 5. 开始上传
        try:
            minio_client.fput_object(bucket_name, minio_object_name, import_file_path)
        except Exception as e:
            raise ValueError(f"{file.filename}文件上传失败 原因:{e}")

    def process_upload_file(self, file: UploadFile):
        """
        处理上传文件
        Returns:
        1.标记当前文件上传节点('upload_file')为正在运行中
        2.将上传的文件保存到本地
        3.将上传的文件保存到minio
        4.标记当前文件上传节点(''upload_file)为运行完毕
        5.需要返回三部分信息（taski_id file_dir import_file_path）
        """

        #1.构建时间日期的文件目录出来
        data_dir = self.get_data_dir()

        #2.生成一个任务id
        task_id = str(uuid.uuid4())

        #3.构建文件的最终归属目录
        file_dir = os.path.join(data_dir, task_id)

        with import_log_context(task_id, 'upload_file'):
            self._task_service.update_task_status(task_id, 'processing')
            self._task_service.mark_node_running(task_id, "upload_file")
            logger.info('开始上传文件：%s', file.filename)
            try:
                import_file_path = self.save_upload_file_to_local(file, file_dir)
                logger.info('文件已保存到本地，正在上传到 MinIO')
                self.save_upload_file_to_minio(import_file_path,file)
                self._task_service.mark_node_done(task_id, "upload_file")
                logger.info('文件上传完成')
            except Exception as exc:
                logger.error('文件上传失败：%s', exc)
                self._task_service.update_task_status(task_id, 'failed')
                raise

        #6.构建返回值
        return task_id, file_dir, import_file_path

    def run_import_graph(self, task_id: str, file_dir: str, import_file_path, user_id: str = '', kb_id: str = ''):
        with import_log_context(task_id):
            return self._run_import_graph(task_id, file_dir, import_file_path, user_id=user_id, kb_id=kb_id)

    def _run_import_graph(self, task_id: str, file_dir: str, import_file_path, user_id: str = '', kb_id: str = ''):
        """
        运行导入graph的流程
        Args:
            task_id:
            file_dir:
            import_file:

        Returns:

        """

        #1.标记任务开始处理
        self._task_service.update_task_status(task_id,"processing")
        append_import_log(task_id, '', '开始执行学习资料导入流程')
        #2.构建LangGraph 初始状态
        global_graph_init_status = create_default_state(
            task_id=task_id, source_type='document', user_id=user_id, kb_id=kb_id,
            file_dir=file_dir, import_file_path=import_file_path,
        )
        try:
            #3. 流式执行整个导入流水线
            for event in kb_import__graph_app.stream(
                global_graph_init_status, config=graph_trace_config("document-import", task_id),
            ):
                for key, value in event.items():
                    print(f"[{task_id}] Completed Node: {key}")

            #4.标记任务完成
            append_import_log(task_id, '', '学习资料导入完成')
            self._task_service.update_task_status(task_id, 'completed')
        except Exception as e:
            set_task_result(task_id, 'error', str(e))
            append_import_log(task_id, '', f'导入失败：{e}', 'ERROR')
            self._task_service.update_task_status(task_id, "failed")
            print(f"[{task_id}] Error: {e}")

    def run_wrong_entry_graph(self, task_id: str, user_id: str, entries: list, question_groups=None):
        """运行错题索引任务，数据由已校验登录身份的业务后端提供。"""
        #1.标记任务开始并构建错题state
        self._task_service.update_task_status(task_id, 'processing')
        state = create_default_state(
            task_id=task_id, source_type='wrong_entry', user_id=user_id,
            entries=entries, question_groups=question_groups if question_groups is not None else [],
        )

        #2.执行错题分支并更新任务状态
        try:
            result = kb_import__graph_app.invoke(
                state, config=graph_trace_config("wrong-entry-import", task_id),
            )
            self._task_service.update_task_status(task_id, 'completed')
            return result
        except Exception:
            self._task_service.update_task_status(task_id, 'failed')
            raise
