# app/api/rag_debug.py
from __future__ import annotations

import os
from typing import Any, Dict

from fastapi import APIRouter, HTTPException

from app.core.config import (
    EMBED_MODEL_NAME,
    FAST_THRESHOLD,
    INDEX_PATH,
    JSONL_PATH,
    MAX_CONTEXT_CHARS,
    META_PATH,
    SLOW_TOPN,
    TOPK,
)
from app.core.deps import get_index, get_meta, get_records

router = APIRouter(prefix="/api/rag", tags=["rag"])


def _debug_enabled() -> bool:
    v = (os.getenv("RAG_DEBUG", "0") or "").strip().lower()
    return v in ("1", "true", "yes", "on")


@router.get("/debug")
def rag_debug() -> Dict[str, Any]:
    # Don’t expose anything unless explicitly enabled
    if not _debug_enabled():
        raise HTTPException(status_code=404, detail="Not found")

    index = get_index()
    meta = get_meta()
    recs = get_records()

    dim = int(getattr(index, "d", -1))
    ntotal = int(getattr(index, "ntotal", 0))

    alignment_ok = (ntotal == len(meta) == len(recs))

    return {
        "embed_model": EMBED_MODEL_NAME,
        "paths": {
            "index": str(INDEX_PATH),
            "meta": str(META_PATH),
            "jsonl": str(JSONL_PATH),
        },
        "index": {"dim": dim, "ntotal": ntotal},
        "rows": {"meta": len(meta), "records": len(recs)},
        "alignment_ok": alignment_ok,
        "params": {
            "topk": TOPK,
            "max_context_chars": MAX_CONTEXT_CHARS,
            "fast_threshold": FAST_THRESHOLD,
            "slow_topn": SLOW_TOPN,
        },
        "env": {"RAG_DEBUG": os.getenv("RAG_DEBUG", "0")},
    }