# scripts/03_build_faiss_aug.py
import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    recs: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    return recs


def strip_safety_tail(text: str) -> str:
    """
    Remove appended safety/disclaimer/triage tails so embeddings are less noisy.
    Works for both VI/EN-ish templates.
    """
    t = (text or "").strip()
    if not t:
        return t

    # remove optional internal tags
    t = re.sub(r"^\s*\[[A-Z0-9_ -]{6,}\]\s*", "", t).strip()

    # common tail markers (VI)
    vi_markers = [
        "\n\nThông tin tham khảo",
        "\nThông tin tham khảo",
        "\n\nLưu ý:",
        "\nLưu ý:",
        "\n\nDấu hiệu cần đi cấp cứu",
        "\nDấu hiệu cần đi cấp cứu",
        "\n\nĐi cấp cứu ngay",
        "\nĐi cấp cứu ngay",
    ]

    # common tail markers (EN)
    en_markers = [
        "\n\nThis is informational",
        "\nThis is informational",
        "\n\nI can provide medical information",
        "\nI can provide medical information",
        "\n\nNote:",
        "\nNote:",
        "\n\nSeek urgent care",
        "\nSeek urgent care",
    ]

    for m in vi_markers + en_markers:
        p = t.find(m)
        if p != -1:
            t = t[:p].strip()

    # also trim trailing standalone red-flag line if exists
    t = re.sub(r"\n{2,}Đi cấp cứu ngay nếu có:.*$", "", t, flags=re.IGNORECASE | re.DOTALL).strip()
    t = re.sub(r"\n{2,}Seek urgent care for:.*$", "", t, flags=re.IGNORECASE | re.DOTALL).strip()

    return t


def get_display_text(r: Dict[str, Any]) -> str:
    # Prefer text_display; fallback to text
    return str(r.get("text_display") or r.get("text") or "").strip()


def get_embed_text(r: Dict[str, Any]) -> str:
    """
    Prefer explicit field text_embed. Otherwise derive from display/text by stripping safety tails.
    """
    t_embed = r.get("text_embed")
    if isinstance(t_embed, str) and t_embed.strip():
        return t_embed.strip()

    # fallback: strip from display/text
    t_display = get_display_text(r)
    if t_display:
        return strip_safety_tail(t_display)

    # fallback: build from Q/A if present
    q = str(r.get("question") or "").strip()
    a = str(r.get("answer") or "").strip()
    if q or a:
        return strip_safety_tail(f"{q}\n{a}".strip())

    return ""


# -----------------------------
# NEW: normalize section labels
# -----------------------------
_VI_DIACRITICS_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễ"
    r"ìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữ"
    r"ỳýỵỷỹđ]",
    re.IGNORECASE,
)

def normalize_section(raw: Any) -> str:
    """
    Normalize EN/VN section/category into a consistent VI label set.
    This fixes logs where 'Safety', 'Treatment - Surgery'... appear mixed with VI.
    """
    s = str(raw or "").strip()
    if not s:
        return "general"

    # If it already looks Vietnamese (has diacritics) -> keep as-is
    if _VI_DIACRITICS_RE.search(s.lower()):
        return s

    low = s.lower().strip()
    low = low.replace("tumour", "tumor")
    low = low.replace("&", "and")

    # direct map (exact-ish)
    direct = {
        "safety": "An toàn/Cấp cứu",
        "an toàn/cấp cứu": "An toàn/Cấp cứu",
        "symptoms": "Triệu chứng",
        "basics": "Kiến thức nền tảng",
        "background": "Kiến thức nền tảng",
        "tumor types": "Các loại u",
        "tumour types": "Các loại u",
        "support and palliative": "Hỗ trợ/Chăm sóc giảm nhẹ",
        "support & palliative": "Hỗ trợ/Chăm sóc giảm nhẹ",
        "diagnosis": "Chẩn đoán",
        "classification": "Phân loại",
        "prognosis": "Tiên lượng",
        "grading": "Cấp độ/Độ ác tính",
        "grade": "Cấp độ/Độ ác tính",
    }
    if low in direct:
        return direct[low]

    # pattern-ish mapping
    if low.startswith("treatment - radiotherapy") or low.startswith("radiotherapy"):
        return "Xạ trị"
    if low.startswith("treatment - surgery") or low.startswith("surgery"):
        return "Điều trị - Phẫu thuật"
    if low.startswith("treatment"):
        return "Điều trị"

    if low.startswith("support"):
        return "Hỗ trợ/Chăm sóc giảm nhẹ"
    if low.startswith("tumor type") or low.startswith("tumour type") or "tumor types" in low or "tumour types" in low:
        return "Các loại u"
    if low.startswith("symptom"):
        return "Triệu chứng"
    if low.startswith("basic"):
        return "Kiến thức nền tảng"

    # biomarkers / molecular / genetics
    if ("biomarker" in low) or ("molecular" in low) or ("gen" in low) or ("gene" in low):
        return "Dấu ấn sinh học/Gen"

    # pituitary buckets (optional but helps logs)
    if low.startswith("pituitary"):
        if "apoplexy" in low or "emergency" in low:
            return "Tuyến yên - Cấp cứu"
        return "Tuyến yên - Tổng quan"

    return s  # fallback keep original


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", required=True, help="brain_docs_aug_dedup.jsonl (or *_dedup.jsonl)")
    ap.add_argument("--index", required=True, help="output .faiss path")
    ap.add_argument("--meta", required=True, help="output meta_index.jsonl path")
    ap.add_argument("--model", default="intfloat/multilingual-e5-small")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--snippet_chars", type=int, default=500)
    args = ap.parse_args()

    jsonl_path = Path(args.jsonl)
    recs = load_jsonl(jsonl_path)

    # ✅ embed only "core" content
    embed_texts = [get_embed_text(r) for r in recs]

    # guard: avoid empty -> still keep alignment but replace with short placeholder
    embed_texts = [t if t.strip() else " " for t in embed_texts]

    embedder = SentenceTransformer(args.model)
    emb = embedder.encode(
        ["passage: " + t for t in embed_texts],
        batch_size=args.batch,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype("float32")

    dim = emb.shape[1]
    index = faiss.IndexFlatIP(dim)  # cosine because normalized
    index.add(emb)

    index_path = Path(args.index)
    meta_path = Path(args.meta)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(index_path))

    # meta: keep DISPLAY snippet (full text with safety) so UI/context remains safe
    with meta_path.open("w", encoding="utf-8") as f:
        for i, r in enumerate(recs):
            display_text = get_display_text(r)

            raw_section = r.get("section", r.get("category", "general") or "general")
            norm_section = normalize_section(raw_section)

            f.write(
                json.dumps(
                    {
                        "i": i,
                        "id": r.get("id", ""),
                        "file": r.get("file", "csv"),
                        "section": norm_section,        
                        "section_raw": str(raw_section), 
                        "chunk": i,
                        "language": r.get("language", "en"),
                        "category": r.get("category", "general"),
                        "reference": r.get("reference", ""),
                        "snippet": (display_text[: int(args.snippet_chars)]),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    print(f"[OK] dim={dim}, ntotal={index.ntotal}")
    print("[OK] wrote index:", index_path)
    print("[OK] wrote meta :", meta_path)


if __name__ == "__main__":
    main()
