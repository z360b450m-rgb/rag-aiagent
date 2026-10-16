import os.path
from uuid import UUID

import uvicorn
from fastapi import FastAPI, File, Form, Header, UploadFile, Depends, BackgroundTasks, Query, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from knowledge.core.paths import get_front_page_dir
from knowledge.schema.upload_schema import UploadResponse
from knowledge.schema.task_schema import TaskStatusResponse
from knowledge.core.deps import get_task_service
from knowledge.core.deps import get_import_file_service
from knowledge.services.import_file_services import ImportFileService
from knowledge.services.task_service import TaskService
from  knowledge.processor.import_process.base import setup_logging


def create_app() -> FastAPI:
    """
    负责创建fastapi实例
    Returns:

    """
    # 1. 实例化FastAPI实例
    app = FastAPI(description="知识库导入")
    setup_logging()

    # 2. 跨域配置（顺便配上:当前项目不会出现）---浏览器会出现
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # 允许任意的源
        allow_credentials=True,  # 允许cookie中携带任意的自定义参数
        allow_methods=["*"],  # 允许任意的请求方式
        allow_headers=["*"],  # 允许请求头中携带任意的我自定义参数
    )

    # 3. 将静态资源的目录挂载到app实例上
    front_page_dir = get_front_page_dir()
    if front_page_dir and os.path.exists(front_page_dir):
        app.mount("/front", StaticFiles(directory=front_page_dir))

    # 4. 注册路由（接收前端发送的各种方式的请求）
    register_router(app)

    # 返回实例
    return app


def register_router(app: FastAPI):
    @app.get("/")
    def read_root():
        return {"Hello": "World"}

    # 1. 处理导入页面访问请求
    @app.get("/import")
    async def import_root():
        return FileResponse(path=os.path.join(get_front_page_dir(), "import.html"))

    # 2. 上传请求
    @app.post("/upload", response_model=UploadResponse)
    def upload_file_endpoint(background_tasks: BackgroundTasks, file: UploadFile = File(...),
                            service: ImportFileService = Depends(get_import_file_service),
                            kb_id: UUID | None = Form(default=None), authorization: str = Header(default='')):
        owner = ''
        if kb_id is not None or authorization:
            from knowledge.api.notebook_index_router import verified_owner
            owner = verified_owner(authorization)
        # 1. 上传文件（本地/minio）
        task_id, file_dir, import_file_path = service.process_upload_file(file)

        # 2. 运行后台任务（跑graph的整个流程）
        background_tasks.add_task(service.run_import_graph, task_id, file_dir, import_file_path,
                                  user_id=owner, kb_id=str(kb_id) if kb_id else '')

        # 3. 返回
        return UploadResponse(message="文件上传成功", task_id=task_id)




    @app.get("/status/{task_id}", response_model=TaskStatusResponse)
    def get_status_endpoint(task_id:str, after: int = Query(default=0, ge=0),
                            task_service:TaskService=Depends(get_task_service)):
        """
        根据任务id 查询任务的状态
        Returns:
        """
        task_info = task_service.get_task_info(task_id, after)
        if not task_info['status']:
            raise HTTPException(404, '导入任务不存在或服务已重启，请重新导入')
        return TaskStatusResponse(**task_info)


if __name__ == '__main__':
    """
    启动web服务器  (fastapi实例)
    uvicorn(性能高)
    """
    setup_logging()
    uvicorn.run(app=create_app(), port=8000, host="localhost")
