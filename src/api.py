"""FastAPI 接口：同步问答 + SSE 流式节点事件 + 触发文档入库。

启动:
    uvicorn src.api:app --reload --port 8000
"""
import json
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from langchain_core.messages import HumanMessage, SystemMessage

from src.config import API_HOST, API_PORT, get_rag_llm
from src.entries import NoteEntryPayload, delete_entry, entry_to_text, upsert_entry
from src.graph import build_graph
from src.ingest import ingest_all, ingest_kb
from src.kb import (
    DEFAULT_KB_ID,
    KnowledgeBase,
    create_kb,
    delete_kb,
    kb_data_dir,
    list_kbs,
    rename_kb,
    resolve_kb_id,
)
from src.retrieval import drop_kb_collection
from src.state import AgentResponse


app = FastAPI(title="RAG-AIAgent (DeepSeek)", version="0.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    question: str
    thread_id: str = "default"
    kb_id: Optional[str] = None


class IngestRequest(BaseModel):
    data_dir: Optional[str] = None  # 已废弃
    reset: bool = False
    kb_id: Optional[str] = None  # 不传则入所有 KB


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat")
def chat(req: ChatRequest):
    """同步返回结构化 AgentResponse。"""
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="question 不能为空")

    agent = build_graph()
    config = {"configurable": {"thread_id": req.thread_id}}
    agent.invoke(
        {"question": req.question, "kb_id": resolve_kb_id(req.kb_id)},
        config=config,
    )
    final_state = agent.get_state(config)
    out = final_state.values.get("final_output")
    if out is None:
        raise HTTPException(status_code=500, detail="未生成结果")
    return out.model_dump()


@app.post("/chat/stream")
def chat_stream(req: ChatRequest):
    """SSE 流式：逐节点推送进度，最后一帧给完整结构化结果。"""
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="question 不能为空")

    agent = build_graph()
    config = {"configurable": {"thread_id": req.thread_id}}
    kb_id = resolve_kb_id(req.kb_id)

    def event_gen():
        try:
            for update in agent.stream(
                {"question": req.question, "kb_id": kb_id},
                config=config,
                stream_mode="updates",
            ):
                for node, patch in update.items():
                    safe = {}
                    for k, v in patch.items():
                        if hasattr(v, "model_dump"):
                            safe[k] = v.model_dump()
                        else:
                            safe[k] = v
                    yield {"event": "node", "data": json.dumps({"node": node, "patch": safe}, ensure_ascii=False)}

            final_state = agent.get_state(config)
            out = final_state.values.get("final_output")
            payload = out.model_dump() if out else {}
            yield {"event": "final", "data": json.dumps(payload, ensure_ascii=False)}
        except Exception as e:
            yield {"event": "error", "data": json.dumps({"message": str(e)}, ensure_ascii=False)}

    return EventSourceResponse(event_gen())


class DeleteEntryRequest(BaseModel):
    id: str


class EntryChatRequest(BaseModel):
    question: str
    entry: NoteEntryPayload
    thread_id: str = "entry-default"
    skill_prompt: Optional[str] = None


@app.post("/chat/entry")
def chat_entry(req: EntryChatRequest):
    """锁定单条错题问答：跳过路由/检索/评分，直接拿 entry 作为唯一上下文生成。"""
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="question 不能为空")

    context = entry_to_text(req.entry)
    base_prompt = (
        "你是错题讲解助手。用户正在复习下方这道错题，请仅基于该错题的题面、"
        "标签、学科、给定答案与解析作答；解题过程可结合通用学科常识展开。\n\n"
        "回答策略：\n"
        "1. 用户问'这题怎么做'/'为什么我错了'/'再出一道类似题' 等问题时，"
        "都视为针对下方错题展开。\n"
        "2. 若题干信息不足以回答（例如用户问的根本不是这道题），"
        "answer 写'该问题与当前错题无关，请回到全库问答模式'，confidence 0.1。\n"
        "3. sources 字段填关键引用片段（题目原文或解析原文）。\n\n"
        f"【当前错题】:\n{context}"
    )
    # 用户自定义 skill 优先 —— 追加在末尾覆盖默认风格
    if req.skill_prompt:
        system_prompt = base_prompt + "\n\n【用户自定义指令 · 优先级最高】\n" + req.skill_prompt
    else:
        system_prompt = base_prompt

    structured = get_rag_llm().with_structured_output(AgentResponse, method="function_calling")

    def event_gen():
        # 复用流式协议：先发一个伪 node 让前端展示进度
        yield {
            "event": "node",
            "data": json.dumps(
                {"node": "entry_locked", "patch": {"entry_id": req.entry.id}},
                ensure_ascii=False,
            ),
        }
        try:
            response: AgentResponse = structured.invoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content=req.question),
            ])
            if not response.sources:
                # 提供回溯依据
                response.sources = [context[:300]] if context else []
            payload = response.model_dump()
        except Exception as e:
            payload = AgentResponse(
                answer=f"[服务暂不可用] {type(e).__name__}: {e}",
                sources=[],
                confidence_score=0.0,
            ).model_dump()
        yield {"event": "final", "data": json.dumps(payload, ensure_ascii=False)}

    return EventSourceResponse(event_gen())


@app.post("/entries/upsert")
def entries_upsert(payload: NoteEntryPayload):
    """前端 notes-app 错题保存时调用，同步到 RAG 索引。"""
    return upsert_entry(payload)


@app.post("/entries/delete")
def entries_delete(req: DeleteEntryRequest):
    """前端 notes-app 错题删除时调用。"""
    deleted = delete_entry(req.id)
    return {"entry_id": req.id, "deleted": deleted}


@app.post("/ingest")
def trigger_ingest(req: IngestRequest):
    """触发文档入库（生产环境应加鉴权）。"""
    if req.kb_id:
        count = ingest_kb(req.kb_id, reset=req.reset)
        return {"kb_id": resolve_kb_id(req.kb_id), "ingested_chunks": count}
    summary = ingest_all(reset=req.reset)
    return {"summary": summary}


# -------- 知识库管理 --------
class CreateKbRequest(BaseModel):
    id: str
    name: str
    description: str = ""


class RenameKbRequest(BaseModel):
    name: str
    description: Optional[str] = None


@app.get("/kbs")
def kbs_list():
    return [kb.model_dump() for kb in list_kbs()]


@app.post("/kbs")
def kbs_create(req: CreateKbRequest):
    try:
        kb = create_kb(req.id, req.name, req.description)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return kb.model_dump()


@app.patch("/kbs/{kb_id}")
def kbs_rename(kb_id: str, req: RenameKbRequest):
    try:
        kb = rename_kb(kb_id, req.name, req.description)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    return kb.model_dump()


@app.delete("/kbs/{kb_id}")
def kbs_delete(kb_id: str):
    try:
        ok = delete_kb(kb_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if not ok:
        raise HTTPException(status_code=404, detail=f"kb '{kb_id}' 不存在")
    # 同时删除 Chroma collection
    drop_kb_collection(kb_id)
    return {"deleted": kb_id}


@app.get("/kbs/{kb_id}/data-dir")
def kbs_data_dir(kb_id: str):
    """返回该 KB 用来 ingest 的本地目录绝对路径，用户把文件拷进去。"""
    import os
    if kb_id != DEFAULT_KB_ID and not any(k.id == kb_id for k in list_kbs()):
        raise HTTPException(status_code=404, detail="kb 不存在")
    path = os.path.abspath(kb_data_dir(kb_id))
    return {"kb_id": kb_id, "data_dir": path}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api:app", host=API_HOST, port=API_PORT, reload=False)
