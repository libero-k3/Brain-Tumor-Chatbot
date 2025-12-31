import argparse, json, re
from pathlib import Path
from collections import Counter

VI_MARKERS = [
    "\n\nThông tin tham khảo",
    "\n\nLưu ý:",
    "\n\nDấu hiệu cần đi cấp cứu",
    "\nDấu hiệu cần đi cấp cứu",
    "\n\nĐi cấp cứu ngay",
    "\nĐi cấp cứu ngay",
]
EN_MARKERS = ["\n\nNote:", "\n\nSeek urgent care", "\nSeek urgent care"]

def strip_safety_tail(text: str, lang: str) -> str:
    t = (text or "").strip()
    markers = VI_MARKERS if lang == "vi" else EN_MARKERS
    for m in markers:
        p = t.find(m)
        if p != -1:
            t = t[:p].strip()
    return t

def norm(s: str) -> str:
    s = (s or "").lower().strip()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[“”\"'`]", "", s)
    return s

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_jsonl", required=True)
    ap.add_argument("--out_jsonl", required=True)
    ap.add_argument("--keep", choices=["first", "longest"], default="longest")
    ap.add_argument("--min_answer_chars", type=int, default=30)
    args = ap.parse_args()

    inp = Path(args.in_jsonl)
    outp = Path(args.out_jsonl)
    outp.parent.mkdir(parents=True, exist_ok=True)

    stats = Counter()
    seen = {}

    def better(a: dict, b: dict) -> dict:
        if args.keep == "first":
            return a
        return a if len((a.get("answer") or "")) >= len((b.get("answer") or "")) else b

    with inp.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            stats["total"] += 1
            r = json.loads(line)

            lang = (r.get("language") or "en").strip().lower()
            a_full = (r.get("answer") or "").strip()
            if len(a_full) < args.min_answer_chars:
                stats["drop_short"] += 1
                continue

            a_core = strip_safety_tail(a_full, lang)
            key = (lang, norm(a_core))

            if key in seen:
                stats["dup"] += 1
                seen[key] = better(seen[key], r)
            else:
                seen[key] = r
                stats["kept"] += 1

            stats[f"lang_{lang}"] += 1

    with outp.open("w", encoding="utf-8") as f:
        for r in seen.values():
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("=== DEDUP BY ANSWER DONE ===")
    print("Total:", stats["total"])
    print("Kept:", stats["kept"])
    print("Dup removed:", stats["dup"])
    print("Dropped short:", stats["drop_short"])
    print("Output:", outp)

if __name__ == "__main__":
    main()
