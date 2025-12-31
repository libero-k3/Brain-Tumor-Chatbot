# app/core/deps.py
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

import faiss
from sentence_transformers import SentenceTransformer

from app.core.config import INDEX_PATH, META_PATH, JSONL_PATH, EMBED_MODEL_NAME


_VI_DIACRITICS = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễ"
    r"ìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữ"
    r"ỳýỵỷỹđ]",
    re.IGNORECASE,
)


def detect_lang(text: str) -> str:
    """
    Simple heuristic language detector: Vietnamese diacritics => 'vi' else 'en'
    """
    t = (text or "").lower()
    return "vi" if _VI_DIACRITICS.search(t) else "en"


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                out.append(json.loads(s))
    return out


@lru_cache(maxsize=1)
def get_embedder() -> SentenceTransformer:
    return SentenceTransformer(EMBED_MODEL_NAME)


@lru_cache(maxsize=1)
def get_index():
    if not INDEX_PATH.exists():
        raise FileNotFoundError(
            f"Missing FAISS index: {INDEX_PATH}\n"
            f"→ Build it (AUG) and ensure INDEX_PATH points to *.faiss"
        )
    return faiss.read_index(str(INDEX_PATH))


@lru_cache(maxsize=1)
def get_meta() -> List[Dict[str, Any]]:
    if not META_PATH.exists():
        raise FileNotFoundError(
            f"Missing meta file: {META_PATH}\n"
            f"→ Build it together with FAISS (meta_index_*.jsonl)"
        )
    return _read_jsonl(META_PATH)


@lru_cache(maxsize=1)
def get_records() -> List[Dict[str, Any]]:
    if not JSONL_PATH.exists():
        raise FileNotFoundError(
            f"Missing records file: {JSONL_PATH}\n"
            f"→ Expected brain_docs_*.jsonl aligned with the FAISS index rows"
        )
    return _read_jsonl(JSONL_PATH)