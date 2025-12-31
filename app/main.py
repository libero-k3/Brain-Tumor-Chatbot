# app/main.py
from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Optional

import anyio
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.chat import router as chat_router
from app.api.health import router as health_router
from app.middleware.api_wrapper import APIWrapperMiddleware


# ----------------------------
# Env helpers
# ----------------------------
def _bool_env(name: str, default: str = "0") -> bool:
    return str(os.getenv(name, default)).strip().lower() in ("1", "true", "yes", "y", "on")


# ----------------------------
# API response helpers (to avoid double wrapping)
# ----------------------------
def _api_response(
    status_code: int,
    success: bool,
    message: str,
    data: Any = None,
    errors: Any = None,
) -> JSONResponse:
    payload = {
        "statusCode": int(status_code),
        "success": bool(success),
        "message": str(message),
        "data": data,
        "errors": errors,
    }
    return JSONResponse(payload, status_code=status_code, headers={"X-API-WRAPPED": "1"})


def success_response(message: str = "OK", data: Any = None) -> JSONResponse:
    return _api_response(200, True, message, data=data, errors=None)


def error_response(status_code: int, message: str, errors: Any = None, data: Any = None) -> JSONResponse:
    return _api_response(status_code, False, message, data=data, errors=errors)


# ----------------------------
# RAG warmup (RAG-only)
# ----------------------------
def _warmup_flag_path() -> Path:
    # Prefer RAG_DIR from config if available
    try:
        from app.core.config import RAG_DIR  # type: ignore

        base = Path(RAG_DIR)
    except Exception:
        base = Path(__file__).resolve().parents[1]  # app/
    return Path(os.getenv("RAG_WARMUP_FLAG", str(base / ".rag_warmup_done")))


def _should_warmup_rag() -> bool:
    if not _bool_env("RAG_WARMUP", "1"):
        return False
    if not _bool_env("RAG_WARMUP_ONCE", "1"):
        return True
    return not _warmup_flag_path().exists()


def _mark_warmup_done() -> None:
    flag = _warmup_flag_path()
    flag.parent.mkdir(parents=True, exist_ok=True)
    try:
        flag.write_text(f"done_at={time.time()}\n", encoding="utf-8")
    except Exception:
        pass


def _warmup_rag_only() -> None:
    """
    Warmup only RAG caches (FAISS/meta/records/embedder) + one tiny query.
    Does NOT touch MRI/TensorFlow.
    """
    from app.core.deps import get_embedder, get_index, get_meta, get_records
    from app.core.retrieval import search_docs

    _ = get_embedder()
    _ = get_index()
    _ = get_meta()
    _ = get_records()

    # "burn" retrieval path quickly
    _ = search_docs("u não là gì", topk=3)


# ----------------------------
# Lifespan
# ----------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Warmup only once per reload (controlled by env + flag file)
    if _should_warmup_rag():
        t0 = time.time()
        try:
            await anyio.to_thread.run_sync(_warmup_rag_only)
            _mark_warmup_done()
            print(f"[RAG] warmup done in {time.time() - t0:.2f}s")
        except Exception as e:
            print(f"[RAG] warmup failed: {e}")
    yield


# ----------------------------
# App factory
# ----------------------------
def create_app() -> FastAPI:
    app = FastAPI(title="Brain Tumor RAG Chatbot API", lifespan=lifespan)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
        allow_credentials=False,
    )

    # Routers
    app.include_router(health_router)
    app.include_router(chat_router)

    # Optional MRI router (to avoid TF load when dev RAG-only)
    if _bool_env("ENABLE_MRI", "1"):
        try:
            from app.api.mri import router as mri_router  # may trigger heavy imports

            app.include_router(mri_router)
        except Exception as e:
            print(f"[MRI] router not loaded: {e}")

    # Optional debug endpoint
    if _bool_env("RAG_DEBUG", "0"):
        try:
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

            @app.get("/api/rag/debug")
            def rag_debug():
                idx = get_index()
                meta = get_meta()
                recs = get_records()
                return success_response(
                    "OK",
                    data={
                        "embed_model": EMBED_MODEL_NAME,
                        "paths": {"index": str(INDEX_PATH), "meta": str(META_PATH), "jsonl": str(JSONL_PATH)},
                        "index": {"dim": int(getattr(idx, "d", 0)), "ntotal": int(getattr(idx, "ntotal", 0))},
                        "rows": {"meta": len(meta), "records": len(recs)},
                        "alignment_ok": (len(meta) == len(recs) == int(getattr(idx, "ntotal", 0))),
                        "params": {
                            "topk": TOPK,
                            "max_context_chars": MAX_CONTEXT_CHARS,
                            "fast_threshold": FAST_THRESHOLD,
                            "slow_topn": SLOW_TOPN,
                        },
                        "env": {"RAG_DEBUG": os.getenv("RAG_DEBUG", "")},
                    },
                )

        except Exception as e:
            print(f"[RAG] debug endpoint not available: {e}")

    # UI (optional)
    base_dir = Path(__file__).resolve().parents[1]  # app/
    ui_dir = base_dir / "ui"
    if ui_dir.exists():
        app.mount("/ui", StaticFiles(directory=str(ui_dir)), name="ui")

        @app.get("/")
        def root():
            idx = ui_dir / "index.html"
            if idx.exists():
                return FileResponse(str(idx))
            return success_response("OK", data={"ui": "missing index.html"})

    # Middleware to wrap API responses
    app.add_middleware(APIWrapperMiddleware)

    # Exception handlers
    @app.exception_handler(RequestValidationError)
    async def _handle_validation(request: Request, exc: RequestValidationError):
        errs = []
        for e in exc.errors():
            loc = ".".join([str(x) for x in e.get("loc", []) if x is not None])
            errs.append({"field": loc, "message": e.get("msg", "Invalid input")})
        return error_response(422, "Validation error", errors=errs)

    @app.exception_handler(HTTPException)
    async def _handle_http(request: Request, exc: HTTPException):
        return error_response(int(exc.status_code), str(exc.detail))

    @app.exception_handler(Exception)
    async def _handle_any(request: Request, exc: Exception):
        return error_response(500, "Server error", errors=[{"field": "server", "message": str(exc)}])

    return app


app = create_app()