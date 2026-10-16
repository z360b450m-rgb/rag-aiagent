"""查询路由"""

import os
import uvicorn
from fastapi import FastAPI, BackgroundTasks, HTTPException, Request, Depends, Query, Header
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from knowledge.core.paths import get_front_page_dir
from knowledge.core.deps import get_query_service
from knowledge.schema.query_schema import QueryRequest, QueryResponse, StreamSubmitResponse
from knowledge.services.query_service import QueryService
from knowledge.utils.sse_util import sse_generator
from knowledge.processor.query_process.base import setup_logging


def create_app() -> FastAPI:
    app = FastAPI(title="Query Service", description="知识库查询服务")
    from knowledge.api.chat_title_router import router as chat_title_router
    app.include_router(chat_title_router)
    from knowledge.api.document_library_router import router as document_library_router
    app.include_router(document_library_router)
    from knowledge.api.notebook_index_router import router as notebook_index_router
    app.include_router(notebook_index_router)
    from knowledge.api.review_importance_router import router as review_importance_router
    app.include_router(review_importance_router)
    from knowledge.api.review_grading_router import router as review_grading_router
    app.include_router(review_grading_router)
    from knowledge.api.review_bundle_router import router as review_bundle_router
    app.include_router(review_bundle_router)
    from knowledge.api.pdf_question_import_router import router as pdf_question_import_router
    app.include_router(pdf_question_import_router)
    from knowledge.api.pdf_document_import_router import router as pdf_document_import_router
    app.include_router(pdf_document_import_router)
    from knowledge.api.image_ocr_router import router as image_ocr_router
    app.include_router(image_ocr_router)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"], allow_credentials=True,
        allow_methods=["*"], allow_headers=["*"],
    )
    front_page_dir = get_front_page_dir()
    if front_page_dir and os.path.exists(front_page_dir):
        app.mount("/front", StaticFiles(directory=front_page_dir))
    register_routes(app)
    return app


def history_owner(authorization: str) -> str:
    #1.登录身份用于所有对话，与是否选择知识库无关。
    if authorization:
        from knowledge.api.notebook_index_router import verified_owner
        return verified_owner(authorization)
    return ''


def register_routes(app: FastAPI):

    @app.get("/chat.html")
    async def chat_page():
        return FileResponse(os.path.join(get_front_page_dir(), "chat.html"))

    @app.post("/query")
    def query(
        request: QueryRequest,
        background_tasks: BackgroundTasks,
        service: QueryService = Depends(get_query_service),
        authorization: str = Header(default=''),
    ):
        #2.先统一历史身份，再单独设置知识库检索范围。
        owner = history_owner(authorization)
        context = {'user_id': owner}
        if request.entry_request:
            if not owner:
                raise HTTPException(status_code=401, detail='请先登录')
            context['entry_request'] = request.entry_request.model_dump()
        if request.kb_ids:
            if not owner:
                raise HTTPException(status_code=401, detail='请先登录')
            context['search_scope'] = 'wrong_entry'
            context['kb_ids'] = [str(value) for value in request.kb_ids]
        if request.entry_request:
            # 卡片指定题目优先于聊天窗口的知识库选择；节点重新校验题目归属。
            context['kb_ids'] = []
        session_id = request.session_id or service.generate_session_id()
        task_id = service.generate_task_id()
        service.submit_query(task_id, request.is_stream)

        if request.is_stream:
            background_tasks.add_task(
                service.run_query_graph, task_id, session_id, request.query, True,
                stats_access_token=authorization,
                **context,
            )
            return StreamSubmitResponse(
                message="Query submitted", session_id=session_id, task_id=task_id
            )

        service.run_query_graph(task_id, session_id, request.query, False,
                                stats_access_token=authorization, **context)
        error = service.get_error(task_id)
        if error:
            raise HTTPException(status_code=500, detail=error)
        answer = service.get_answer(task_id)
        return QueryResponse(message="处理完成", session_id=session_id, answer=answer,
                             clarification_choices=service.get_choices(task_id))

    @app.get("/stream/{task_id}")
    async def stream(task_id: str, request: Request):
        return StreamingResponse(
            sse_generator(task_id, request), media_type="text/event-stream",
        )

    @app.get("/history/{session_id}")
    def get_history(
        session_id: str, limit: int = Query(50, ge=1, le=200),
        service: QueryService = Depends(get_query_service),
        authorization: str = Header(default=''),
    ):
        owner = history_owner(authorization)
        try:
            items = service.get_history(session_id, limit, user_id=owner)
            return {"session_id": session_id, "items": items}
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"history error: {e}")

    @app.delete("/history/{session_id}")
    def clear_chat_history(
        session_id: str,
        service: QueryService = Depends(get_query_service),
        authorization: str = Header(default=''),
    ):
        owner = history_owner(authorization)
        try:
            count = service.clear_history(session_id, user_id=owner)
            return {"message": "History cleared", "deleted_count": count}
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"history error: {e}")


if __name__ == "__main__":
    setup_logging()
    uvicorn.run(app=create_app(), host="0.0.0.0", port=8001)
