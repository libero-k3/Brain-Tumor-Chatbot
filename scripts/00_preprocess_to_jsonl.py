import argparse, json, re, hashlib
from pathlib import Path
import pandas as pd

def norm_text(s: str) -> str:
    s = "" if s is None else str(s)
    s = s.strip()
    s = re.sub(r"\s+", " ", s)
    return s

def make_id(lang: str, q: str, a: str) -> str:
    h = hashlib.sha1((lang + "||" + q + "||" + a).encode("utf-8")).hexdigest()[:16]
    return f"{lang}_{h}"

def pick_col(df, candidates):
    cols_lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in cols_lower:
            return cols_lower[cand.lower()]
    return None

def load_csv(path: Path):
    # UTF-8/UTF-8-SIG compatibility on Windows
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except Exception:
        return pd.read_csv(path, encoding="utf-8")

def df_to_records(df: pd.DataFrame, lang: str):
    q_col = pick_col(df, ["Question", "question", "Q"])
    a_col = pick_col(df, ["Answer", "answer", "A"])
    cat_col = pick_col(df, ["Category", "category"])
    ref_col = pick_col(df, ["Reference (Nguồn)", "Reference", "Nguồn", "source"])

    if q_col is None or a_col is None:
        raise ValueError(f"CSV thiếu cột Question/Answer (lang={lang}). Columns={list(df.columns)}")

    records = []
    for _, row in df.iterrows():
        q = norm_text(row.get(q_col, ""))
        a = norm_text(row.get(a_col, ""))

        if len(q) < 4 or len(a) < 20:
            continue

        cat = norm_text(row.get(cat_col, "")) if cat_col else ""
        ref = norm_text(row.get(ref_col, "")) if ref_col else ""

        text = f"Hỏi: {q}\nĐáp: {a}" if lang == "vi" else f"Q: {q}\nA: {a}"

        records.append({
            "id": make_id(lang, q, a),
            "language": lang,
            "category": cat or "general",
            "reference": ref,              # chỉ giữ string từ CSV, không đọc file nguồn
            "question": q,
            "answer": a,
            "text": text,                  # dùng để embedding
            "file": "csv",
            "section": cat or "general",
        })
    return records

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--csv_dir",
        default=r"data\raw_docs\csv",
        help=r"Folder chứa 2 file CSV (mặc định: data\raw_docs\csv)",
    )
    ap.add_argument("--vi_name", default="brain_tumor_chatbot_training_VI_clean_dedup.csv")
    ap.add_argument("--en_name", default="brain_tumor_chatbot_training_EN_dedup.csv")
    ap.add_argument("--out", default=r"data\processed\rag\brain_docs.jsonl")
    args = ap.parse_args()

    csv_dir = Path(args.csv_dir)
    vi_path = csv_dir / args.vi_name
    en_path = csv_dir / args.en_name

    if not vi_path.exists():
        raise FileNotFoundError(f"Không thấy VI CSV: {vi_path}")
    if not en_path.exists():
        raise FileNotFoundError(f"Không thấy EN CSV: {en_path}")

    vi = load_csv(vi_path)
    en = load_csv(en_path)

    recs = []
    recs += df_to_records(vi, "vi")
    recs += df_to_records(en, "en")

    # dedupe theo id
    seen = set()
    final = []
    for r in recs:
        if r["id"] in seen:
            continue
        seen.add(r["id"])
        final.append(r)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as f:
        for r in final:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[OK] Wrote {len(final)} records -> {out_path}")

if __name__ == "__main__":
    main()