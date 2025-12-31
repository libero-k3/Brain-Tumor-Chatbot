import argparse, json, re, random
from pathlib import Path
from copy import deepcopy
from collections import Counter

# =========================
# 1) CONFIG: categories + triage
# =========================
HIGH_RISK_CATS = {
    # VI
    "Triệu chứng", "Chẩn đoán", "Cấp độ/Độ ác tính", "Điều trị", "Xạ trị",
    # EN
    "Symptoms", "Diagnosis", "Grading", "Treatment - Radiotherapy", "Treatment",
}

MED_RISK_CATS = {
    # VI
    "Kiến thức nền tảng", "Các loại u",
    # EN
    "Basics", "Tumour types",
}

VI_RED_FLAG_KW = re.compile(
    r"(đau đầu tăng|co giật|yếu liệt|tê bì|nói khó|lú lẫn|rối loạn ý thức|nôn vọt|nhìn mờ|mất thị lực|liệt)",
    re.IGNORECASE,
)
EN_RED_FLAG_KW = re.compile(
    r"(worsening headache|seizure|weakness|numbness|speech|vision|confusion|vomiting|loss of consciousness)",
    re.IGNORECASE,
)

# =========================
# 2) SAFETY TEMPLATES (v2: ngắn + hạn chế spam)
# =========================
VI_SHORT = "Thông tin tham khảo, không thay thế tư vấn bác sĩ."
EN_SHORT = "Info only; not a substitute for a clinician."

VI_RED_FLAGS = (
    "Dấu hiệu cần đi cấp cứu: đau đầu tăng nhanh/khác thường, co giật, yếu liệt/tê bì một bên, "
    "nói khó, nhìn mờ tăng dần, nôn vọt, lú lẫn/rối loạn ý thức."
)
EN_RED_FLAGS = (
    "Seek urgent care for red flags: rapidly worsening headache, seizures, one-sided weakness/numbness, "
    "speech/vision changes, persistent vomiting, confusion or reduced consciousness."
)

# Regex nhận diện disclaimer cũ để loại bỏ (nếu answer đã từng bị chèn)
VI_OLD_RE = re.compile(
    r"(\n\s*\n)?(Lưu ý:.*?$|Mình chỉ hỗ trợ.*?$)(\n.*cấp cứu.*?$)?",
    re.IGNORECASE | re.MULTILINE,
)
EN_OLD_RE = re.compile(
    r"(\n\s*\n)?(Note:.*?$|I can provide.*?$)(\n.*urgent care.*?$|\n.*Seek urgent care.*?$)?",
    re.IGNORECASE | re.MULTILINE,
)

def strip_old_safety(answer: str, lang: str) -> str:
    a = (answer or "").strip()
    if lang == "vi":
        a = re.sub(VI_OLD_RE, "", a).strip()
    else:
        a = re.sub(EN_OLD_RE, "", a).strip()
    return a

def risk_tier(category: str, user_text: str, lang: str) -> str:
    # keyword red flags -> high
    if lang == "vi" and VI_RED_FLAG_KW.search(user_text or ""):
        return "high"
    if lang == "en" and EN_RED_FLAG_KW.search(user_text or ""):
        return "high"

    # category mapping
    if category in HIGH_RISK_CATS:
        return "high"
    if category in MED_RISK_CATS:
        return "med"
    return "low"

def apply_safety_v2(answer: str, lang: str, tier: str, force_triage: bool) -> str:
    """
    Policy v2:
      - low: add short disclaimer with p=0.20
      - med: add short disclaimer with p=0.45
      - high: always add short disclaimer
      - triage: high -> add red flags with p=0.75 (or force_triage)
    """
    a = (answer or "").strip()
    if lang == "vi":
        short, red = VI_SHORT, VI_RED_FLAGS
        p_low, p_med, p_triage = 0.20, 0.45, 0.75
    else:
        short, red = EN_SHORT, EN_RED_FLAGS
        p_low, p_med, p_triage = 0.20, 0.45, 0.75

    add_short = False
    add_triage = False

    if tier == "low":
        add_short = random.random() < p_low
    elif tier == "med":
        add_short = random.random() < p_med
    else:  # high
        add_short = True
        add_triage = force_triage or (random.random() < p_triage)

    parts = [a]
    if add_short:
        parts.append(short)
    if add_triage:
        parts.append(red)

    return "\n\n".join([p for p in parts if p]).strip()

def system_prompt(lang: str) -> str:
    if lang == "vi":
        return (
            "Bạn là trợ lý hỗ trợ thông tin về u não. Trả lời rõ ràng, ngắn gọn. "
            "Không chẩn đoán. Khi thiếu thông tin, hãy hỏi lại. "
            "Nhắc đi khám/cấp cứu khi có dấu hiệu nguy hiểm."
        )
    return (
        "You are a brain-tumour medical support assistant. Be clear and concise. "
        "Do not diagnose. Ask follow-up questions if key details are missing. "
        "Add urgent-care advice for red flags."
    )

def build_multiturn(lang: str, user_q: str, final_answer: str):
    """Sinh 1 mẫu 2-turn: assistant hỏi thêm, user trả lời chung chung, assistant trả lời."""
    if lang == "vi":
        ask_more = (
            "Mình có thể hỗ trợ thông tin, nhưng để an toàn bạn cho mình biết thêm:\n"
            "1) Triệu chứng bắt đầu từ khi nào và có tăng dần không?\n"
            "2) Có co giật, yếu/tê một bên, nói khó, nhìn mờ, nôn vọt không?\n"
            "3) Bạn bao nhiêu tuổi và đã chụp CT/MRI hay khám bác sĩ chưa?"
        )
        user_more = (
            "Mình bị khoảng 2 tuần, có tăng nhẹ. Chưa co giật. Thỉnh thoảng chóng mặt, "
            "chưa chụp MRI/CT và chưa đi khám."
        )
    else:
        ask_more = (
            "I can share information, but to be safe, could you tell me:\n"
            "1) When did symptoms start and are they worsening?\n"
            "2) Any seizures, one-sided weakness/numbness, speech/vision changes, or persistent vomiting?\n"
            "3) Your age and whether you’ve had CT/MRI or seen a clinician?"
        )
        user_more = (
            "About 2 weeks, slightly worse. No seizures. Occasional dizziness. "
            "No CT/MRI yet and haven’t seen a clinician."
        )

    return [
        {"role": "system", "content": system_prompt(lang)},
        {"role": "user", "content": user_q},
        {"role": "assistant", "content": ask_more},
        {"role": "user", "content": user_more},
        {"role": "assistant", "content": final_answer},
    ]

def safety_rate_on_sft(examples):
    vi_total = vi_safe = 0
    en_total = en_safe = 0
    vi_re = re.compile(r"(Thông tin tham khảo|không thay thế|bác sĩ|cấp cứu)", re.IGNORECASE)
    en_re = re.compile(r"(Info only|not a substitute|clinician|urgent care|Seek urgent care)", re.IGNORECASE)

    for ex in examples:
        lang = ex.get("language", "en")
        msgs = ex.get("messages", [])
        # lấy assistant cuối cùng
        asst = ""
        for m in reversed(msgs):
            if m.get("role") == "assistant":
                asst = m.get("content", "") or ""
                break

        if lang == "vi":
            vi_total += 1
            if vi_re.search(asst):
                vi_safe += 1
        else:
            en_total += 1
            if en_re.search(asst):
                en_safe += 1

    return (vi_safe/max(vi_total,1), en_safe/max(en_total,1))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_jsonl", required=True, help="brain_docs.jsonl (Q/A schema)")
    ap.add_argument("--out_sft", required=True, help="output sft_chat.jsonl (v2)")
    ap.add_argument("--out_aug_jsonl", default="", help="optional: write brain_docs_aug.jsonl for RAG (v2 answers)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--add_multiturn", action="store_true")
    ap.add_argument("--multiturn_ratio", type=float, default=0.10, help="only for high-risk cats")
    args = ap.parse_args()

    random.seed(args.seed)

    in_path = Path(args.in_jsonl)
    out_sft = Path(args.out_sft)
    out_sft.parent.mkdir(parents=True, exist_ok=True)

    records = []
    with in_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    improved_records = []
    sft_examples = []

    cat_counter = Counter()

    for r in records:
        rr = deepcopy(r)
        lang = rr.get("language", "en")
        cat = rr.get("category", "general") or "general"
        q = (rr.get("question", "") or "").strip()
        a = (rr.get("answer", "") or "").strip()

        cat_counter[cat] += 1

        # remove old disclaimer if any
        a_clean = strip_old_safety(a, lang)

        # tier
        tier = risk_tier(cat, q, lang)
        force_triage = (lang == "vi" and bool(VI_RED_FLAG_KW.search(q))) or (lang == "en" and bool(EN_RED_FLAG_KW.search(q)))

        # apply v2 safety
        a_v2 = apply_safety_v2(a_clean, lang, tier, force_triage=force_triage)

        # update record for optional RAG output
        rr["answer"] = a_v2
        rr["text"] = (f"Hỏi: {q}\nĐáp: {a_v2}") if lang == "vi" else (f"Q: {q}\nA: {a_v2}")
        improved_records.append(rr)

        # build SFT example
        if args.add_multiturn and (cat in HIGH_RISK_CATS) and random.random() < args.multiturn_ratio:
            msgs = build_multiturn(lang, q, a_v2)
        else:
            msgs = [
                {"role": "system", "content": system_prompt(lang)},
                {"role": "user", "content": q},
                {"role": "assistant", "content": a_v2},
            ]

        sft_examples.append({
            "messages": msgs,
            "language": lang,
            "category": cat,
            "reference": rr.get("reference", ""),
            "id": rr.get("id", ""),
        })

    # write SFT
    with out_sft.open("w", encoding="utf-8") as f:
        for ex in sft_examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    vi_rate, en_rate = safety_rate_on_sft(sft_examples)
    print(f"[OK] wrote SFT -> {out_sft}")
    print(f"[SFT safety rate] VI={vi_rate:.2%}, EN={en_rate:.2%}, total={len(sft_examples)}")
    print("[Top categories]", cat_counter.most_common(10))

    # optional write augmented brain_docs jsonl (for RAG)
    if args.out_aug_jsonl:
        out_aug = Path(args.out_aug_jsonl)
        out_aug.parent.mkdir(parents=True, exist_ok=True)
        with out_aug.open("w", encoding="utf-8") as f:
            for rr in improved_records:
                f.write(json.dumps(rr, ensure_ascii=False) + "\n")
        print(f"[OK] wrote augmented RAG jsonl -> {out_aug}")

if __name__ == "__main__":
    main()
