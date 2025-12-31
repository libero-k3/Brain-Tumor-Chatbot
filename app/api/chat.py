import asyncio
import anyio
from fastapi import APIRouter
from app.schemas.chat import ChatRequest, ChatResponse, SearchRequest, SearchResponse
from app.core.rag import rag_chat
from app.core.retrieval import search_docs
from app.core.guardrails import guardrail_chat

router = APIRouter(prefix="/api", tags=["chat"])

@router.post("/chat")
async def chat(req: ChatRequest):
    history_pairs = [(t.user, t.bot) for t in req.history]

    gr = guardrail_chat(req.message, history_pairs)
    if gr is not None:
        return gr

    result = await asyncio.wait_for(
        anyio.to_thread.run_sync(rag_chat, req.message, history_pairs),
        timeout=90,
    )
    return result

@router.post("/search")
def search(req: SearchRequest):
    hits = search_docs(req.query, topk=req.topk)

    lang = detect_lang(req.query)
    if is_diagnosis_intent(req.query, lang):
        hits = reorder_hits_for_diag(req.query, hits, lang)

    return {"hits": hits}
