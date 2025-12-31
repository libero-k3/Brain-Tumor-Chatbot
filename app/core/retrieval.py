# app/core/retrieval.py
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set

import numpy as np

from app.core.config import TOPK, MAX_CONTEXT_CHARS
from app.core.deps import get_index, get_embedder, get_meta, get_records, detect_lang


# ---------- Embedding ----------
def embed_query(query: str) -> np.ndarray:
    """
    Embed query using E5-style prefix.
    Must match the embedder used when building FAISS.
    Returns shape (1, dim) float32, normalized.
    """
    model = get_embedder()
    vec = model.encode(
        ["query: " + (query or "")],
        normalize_embeddings=True,
    ).astype("float32")
    return vec


# ---------- Helpers for diversity ----------
_VI_STRIP_MARKERS = [
    "\n\nThông tin tham khảo",
    "\n\nLưu ý:",
    "\n\nDấu hiệu cần đi cấp cứu",
    "\nDấu hiệu cần đi cấp cứu",
    "\n\nĐi cấp cứu ngay",
    "\nĐi cấp cứu ngay",
]
_EN_STRIP_MARKERS = [
    "\n\nNote:",
    "\n\nSeek urgent care",
    "\nSeek urgent care",
]


def _strip_safety_tail(text: str, lang: str) -> str:
    t = (text or "").strip()
    if not t:
        return t
    markers = _VI_STRIP_MARKERS if lang == "vi" else _EN_STRIP_MARKERS
    for m in markers:
        p = t.find(m)
        if p != -1:
            t = t[:p].strip()
    return t


def _norm_text(text: str) -> str:
    t = (text or "").lower().strip()
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"[^\w\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _token_set(text: str) -> Set[str]:
    t = _norm_text(text)
    toks = [w for w in t.split(" ") if len(w) >= 3]
    return set(toks)


def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return float(inter) / float(union) if union else 0.0


def _mmr_select(
    candidates: List[Dict[str, Any]],
    topk: int,
    q_lang: str,
    lambda_sim: float = 0.18,
    lambda_sec: float = 0.04,
    hard_unique_sections: bool = True,
) -> List[Dict[str, Any]]:
    """
    MMR-lite + hard-cap section (optional)

    adjusted = base_score - lambda_sim * max_similarity - lambda_sec * section_dup

    - base_score: FAISS score (+ tiny bonus if same language)
    - similarity: Jaccard on token sets of core snippet (strip safety tails)
    - section_dup: 1 if section already appeared in selected else 0

    hard_unique_sections=True:
      - ưu tiên KHÔNG trùng section
      - chỉ cho phép trùng section nếu không còn đủ lựa chọn để fill topk
    """
    if not candidates:
        return []

    # precompute token sets for speed
    for h in candidates:
        core = h.get("_core_snippet", "") or h.get("snippet", "") or ""
        h["_tok"] = _token_set(core)

    selected: List[Dict[str, Any]] = []
    used_sections: Set[str] = set()

    def pick_best(allow_section_dup: bool) -> Optional[int]:
        best_i: Optional[int] = None
        best_val = -1e18

        for i, h in enumerate(candidates):
            sec = str(h.get("section") or "")
            if (not allow_section_dup) and sec in used_sections:
                continue

            base = float(h.get("score", 0.0))
            if h.get("language") == q_lang:
                base += 0.01  # tiny bias only

            sec_dup = 1.0 if sec in used_sections else 0.0

            max_sim = 0.0
            if selected:
                ht = h.get("_tok") or set()
                for s in selected:
                    st = s.get("_tok") or set()
                    sim = _jaccard(ht, st)
                    if sim > max_sim:
                        max_sim = sim

            val = base - (lambda_sim * max_sim) - (lambda_sec * sec_dup)
            if val > best_val:
                best_val = val
                best_i = i

        return best_i

    while candidates and len(selected) < topk:
        # pass 1: try unique sections first
        best_i = None
        if hard_unique_sections:
            best_i = pick_best(allow_section_dup=False)

        # pass 2: if cannot fill (or hard cap off), allow duplicates
        if best_i is None:
            best_i = pick_best(allow_section_dup=True)

        if best_i is None:
            break

        pick = candidates.pop(best_i)
        selected.append(pick)
        used_sections.add(str(pick.get("section") or ""))

    # cleanup helper fields
    for h in selected:
        h.pop("_tok", None)
        h.pop("_core_snippet", None)

    return selected


def search_docs(query: str, topk: Optional[int] = None):
    """
    Search FAISS and return list of hits.

    Hit fields:
      score, file, section, chunk, snippet, language
    Extra:
      i: int (row id in FAISS / records / meta)
    """
    if topk is None:
        topk = TOPK

    index = get_index()
    meta = get_meta()
    records = get_records()
    q_lang = detect_lang(query)

    qv = embed_query(query)

    # over-retrieve for diversity selection
    k = max(int(topk) * 8, 48)
    scores, idxs = index.search(qv, k)

    candidates: List[Dict[str, Any]] = []
    for score, i in zip(scores[0].tolist(), idxs[0].tolist()):
        if i < 0 or i >= len(records):
            continue

        r = records[i]
        m = meta[i] if i < len(meta) else {}

        file_ = m.get("file") or r.get("file", "unknown")
        section_ = m.get("section") or r.get("section") or r.get("category", "general")
        chunk_ = int(m.get("chunk", i))
        lang_ = r.get("language", "en")

        raw_snip = (m.get("snippet") or r.get("text") or "")[:320]
        core_snip = _strip_safety_tail(raw_snip, q_lang)  # strip using query lang as proxy

        candidates.append(
            {
                "score": float(score),
                "file": file_,
                "section": section_,
                "chunk": chunk_,
                "snippet": raw_snip,
                "language": lang_,
                "i": int(i),
                "_core_snippet": core_snip,
            }
        )

    if not candidates:
        return []

    # ✅ hard-cap unique sections first, then relax only if needed
    selected = _mmr_select(
        candidates,
        topk=int(topk),
        q_lang=q_lang,
        lambda_sim=0.18,
        lambda_sec=0.04,
        hard_unique_sections=True,
    )
    return selected


def build_context(hits, max_chars: Optional[int] = None) -> str:
    """
    Build a compact context string (optional) for LLM summarization.
    """
    if max_chars is None:
        max_chars = MAX_CONTEXT_CHARS

    parts = []
    total = 0
    for h in hits:
        block = f"[{h['file']}#{h['chunk']}:{h['section']}]\n{h['snippet']}\n"
        if total + len(block) > max_chars:
            break
        parts.append(block)
        total += len(block)

    return "\n".join(parts).strip()