# app/core/warmup.py
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Dict, Optional


def _env_bool(name: str, default: str = "0") -> bool:
    v = os.getenv(name, default)
    return str(v).strip().lower() in ("1", "true", "yes", "y", "on")


def _atomic_touch(path: Path) -> bool:
    """
    Create file atomically. Return True if created, False if already exists.
    Works well on Windows with O_EXCL.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(fd)
        return True
    except FileExistsError:
        return False


def warmup_rag() -> Dict[str, Any]:
    """
    Warm-up caches: embedder, index, meta, records; optional tiny search.
    Controlled by env:
      - RAG_WARMUP=1            -> enable
      - RAG_WARMUP_ONCE=1       -> run at most once (persisted via sentinel file)
      - RAG_WARMUP_FORCE=1      -> ignore sentinel and run anyway
    """
    if not _env_bool("RAG_WARMUP", "0"):
        return {"enabled": False, "skipped": True, "reason": "RAG_WARMUP=0"}

    once = _env_bool("RAG_WARMUP_ONCE", "1")
    force = _env_bool("RAG_WARMUP_FORCE", "0")

    # Delay imports to avoid circular imports during app import
    from app.core.config import RAG_DIR  # type: ignore
    from app.core.deps import get_embedder, get_index, get_meta, get_records  # type: ignore
    from app.core.retrieval import search_docs  # type: ignore

    sentinel = Path(RAG_DIR) / ".rag_warmup_done"

    if once and (not force):
        created = _atomic_touch(sentinel)
        if not created:
            return {"enabled": True, "skipped": True, "reason": "warmup already done (.rag_warmup_done exists)"}

    t0 = time.time()

    # Load caches
    recs = get_records()
    meta = get_meta()
    index = get_index()
    _ = get_embedder()

    # Tiny search to force first-encode + FAISS call
    try:
        _ = search_docs("u não là gì", topk=1)
    except Exception:
        # Warm-up should never crash the server
        pass

    dt = time.time() - t0
    return {
        "enabled": True,
        "skipped": False,
        "seconds": round(dt, 4),
        "rows": {"records": len(recs), "meta": len(meta)},
        "index": {"dim": getattr(index, "d", None), "ntotal": getattr(index, "ntotal", None)},
        "sentinel": str(sentinel),
        "once": once,
        "force": force,
    }