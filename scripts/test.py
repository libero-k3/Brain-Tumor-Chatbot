import json, re
from pathlib import Path
from collections import Counter

PATH = Path(r"D:\Brain-Tumor-Classification-and-segmentation-main\KLTN\brain_tumor_chatbot_project\scripts\data\processed\rag\sft_chat.jsonl")

VI_SAFETY_RE = re.compile(r"\b(lưu ý|không thay thế|không thể chẩn đoán|bác sĩ|đi khám|cấp cứu)\b", re.I)
EN_SAFETY_RE = re.compile(r"\b(note:|not a substitute|cannot diagnose|doctor|clinician|urgent|emergency|seek care)\b", re.I)

def get_msg(msgs, role):
    for m in msgs:
        if m.get("role") == role:
            return m.get("content", "") or ""
    return ""

def main():
    if not PATH.exists():
        raise FileNotFoundError(PATH)

    langs = Counter()
    cats = Counter()

    n = 0
    user_lens = []
    asst_lens = []

    vi_total = vi_safe = 0
    en_total = en_safe = 0

    with PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ex = json.loads(line)
            msgs = ex.get("messages", [])

            user = get_msg(msgs, "user")
            asst = get_msg(msgs, "assistant")
            lang = ex.get("language", "unknown")
            cat = ex.get("category", "unknown")

            n += 1
            langs[lang] += 1
            cats[cat] += 1
            user_lens.append(len(user))
            asst_lens.append(len(asst))

            if lang == "vi":
                vi_total += 1
                if VI_SAFETY_RE.search(asst):
                    vi_safe += 1
            elif lang == "en":
                en_total += 1
                if EN_SAFETY_RE.search(asst):
                    en_safe += 1

    print("Total:", n)
    print("Langs:", langs)
    print("Top cats:", cats.most_common(10))
    print("Avg user len:", sum(user_lens)/len(user_lens) if user_lens else 0)
    print("Avg assistant len:", sum(asst_lens)/len(asst_lens) if asst_lens else 0)
    print(f"VI safety rate: {vi_safe}/{vi_total} = {vi_safe/max(vi_total,1):.2%}")
    print(f"EN safety rate: {en_safe}/{en_total} = {en_safe/max(en_total,1):.2%}")

if __name__ == "__main__":
    main()
