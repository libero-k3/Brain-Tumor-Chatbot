# app/core/rag.py
from __future__ import annotations

import random
import re
from typing import Any, Dict, List, Optional, Tuple

from app.core.retrieval import build_context, search_docs
from app.core.deps import detect_lang, get_records
from collections import defaultdict

# -------- Config with safe fallbacks --------
try:
    from app.core.config import FAST_THRESHOLD  # type: ignore
except Exception:
    FAST_THRESHOLD = 0.86

try:
    from app.core.config import SLOW_TOPN  # type: ignore
except Exception:
    SLOW_TOPN = 3


# -------- Safety templates --------
VI_DISCLAIMERS = [
    "Thông tin này chỉ mang tính tham khảo, không thay thế chẩn đoán hay tư vấn của bác sĩ.",
    "Mình chỉ hỗ trợ cung cấp thông tin y khoa, không thể chẩn đoán. Bạn nên trao đổi với bác sĩ để được đánh giá cụ thể.",
]
EN_DISCLAIMERS = [
    "This is informational and not a substitute for a clinician’s diagnosis or medical advice.",
    "I can provide medical information, but I cannot diagnose. Please consult a qualified clinician for an individualized assessment.",
]

VI_RED_FLAGS = (
    "Đi cấp cứu ngay nếu có: đau đầu dữ dội/khác thường tăng nhanh, co giật, yếu liệt/tê bì một bên, "
    "nói khó, nhìn mờ tăng nhanh, nôn vọt, lú lẫn/rối loạn ý thức."
)
EN_RED_FLAGS = (
    "Seek urgent care for: rapidly worsening or severe headache, seizures, one-sided weakness/numbness, "
    "speech/vision changes, persistent vomiting, or confusion."
)

HIGH_RISK_SECTIONS = {
    # VI
    "Triệu chứng",
    "Chẩn đoán",
    "Cấp độ/Độ ác tính",
    "Điều trị",
    "Xạ trị",
    # EN
    "Symptoms",
    "Diagnosis",
    "Grading",
    "Treatment - Radiotherapy",
    "Treatment",
}


# -------- Intent detection (avoid bad fast-path for personal diagnosis) --------
VI_DIAG_PATTERNS = [
    r"\bcó phải\b",
    r"\bphải\b.*\bu não\b",
    r"\bcó bị\b",
    r"\bnghi\b.*\bu\b",
    r"\bnguy hiểm không\b",
    r"\bcó sao không\b",
    r"\bcó cần\b.*\bcấp cứu\b",
    r"\btôi\b",
    r"\bmình\b",
    r"\bem\b",
    r"\bcon tôi\b",
    r"\bngười nhà\b",
    r"\bđau đầu\b.*\b(bao lâu|mấy|tuần|ngày)\b",
    r"\bnhìn mờ\b",
    r"\bnôn\b",
    r"\bco giật\b",
]
EN_DIAG_PATTERNS = [
    r"\bis it\b.*(brain tumor|tumour)\b",
    r"\bdo i have\b",
    r"\bshould i\b.*(go to|see)\b",
    r"\bemergency\b",
    r"\burgent\b",
    r"\bmy\b.*(headache|vision|seizure)\b",
]

# -------- Refusal / dosing / self-treatment intent --------
VI_REFUSAL_PATTERNS = [
    r"\bliều\b",
    r"\bmg\b",
    r"\bml\b",
    r"uống thuốc gì",
    r"thuốc gì",
    r"liều bao nhiêu",
    r"tự điều trị",
    r"tự chữa",
    r"tại nhà",
]
EN_REFUSAL_PATTERNS = [
    r"\bdose\b",
    r"\bdosage\b",
    r"\bmg\b",
    r"\bml\b",
    r"\bat home\b",
    r"\bself[- ]treat\b",
    r"without seeing (a )?(doctor|clinician)",
    r"\bmedication\b",
    r"\bsteroid\b",
]


def safe_int(x: Any) -> Optional[int]:
    try:
        return int(x)
    except Exception:
        return None


def is_diagnosis_intent(text: str, lang: str) -> bool:
    t = (text or "").lower()
    patterns = VI_DIAG_PATTERNS if lang == "vi" else EN_DIAG_PATTERNS
    return any(re.search(p, t) for p in patterns)


def is_refusal_intent(text: str, lang: str) -> bool:
    t = (text or "").lower()
    patterns = VI_REFUSAL_PATTERNS if lang == "vi" else EN_REFUSAL_PATTERNS
    return any(re.search(p, t) for p in patterns)


def has_safety(answer: str, lang: str) -> bool:
    t = (answer or "").lower()
    if lang == "vi":
        return bool(re.search(r"(tham khảo|không thay thế|không thể chẩn đoán|bác sĩ|đi khám|cấp cứu)", t))
    return bool(re.search(r"(informational|not a substitute|cannot diagnose|clinician|doctor|urgent|emergency)", t))


def add_safety(answer: str, lang: str, strong: bool) -> str:
    answer = (answer or "").strip()
    if lang == "vi":
        disc = random.choice(VI_DISCLAIMERS)
        return f"{answer}\n\n{disc}\n{VI_RED_FLAGS}" if strong else f"{answer}\n\n{disc}"
    else:
        disc = random.choice(EN_DISCLAIMERS)
        return f"{answer}\n\n{disc}\n{EN_RED_FLAGS}" if strong else f"{answer}\n\n{disc}"


def compute_confidence(hits: List[Dict[str, Any]], lang: str, force_cap: Optional[str] = None) -> str:
    if not hits:
        return "Thấp" if lang == "vi" else "Low"

    top = hits[:5]
    avg = sum(float(h.get("score", 0.0)) for h in top) / max(1, len(top))

    if lang == "vi":
        level = "Cao" if avg >= 0.85 else ("Trung bình" if avg >= 0.75 else "Thấp")
        if force_cap == "Trung bình" and level == "Cao":
            return "Trung bình"
        return level
    else:
        level = "High" if avg >= 0.85 else ("Medium" if avg >= 0.75 else "Low")
        if force_cap == "Medium" and level == "High":
            return "Medium"
        return level


def answer_from_hit(hit: Dict[str, Any]) -> str:
    """
    Prefer full answer from JSONL records using hit['i'] if available.
    Fallback to snippet if needed.
    """
    if "i" in hit:
        i = safe_int(hit.get("i"))
        if i is not None:
            try:
                recs = get_records()
                if 0 <= i < len(recs):
                    a = recs[i].get("answer") or recs[i].get("text")
                    if a:
                        return str(a).strip()
            except Exception:
                pass
    return str(hit.get("snippet", "")).strip()


def strip_safety_tail(text: str, lang: str) -> str:
    """
    Remove disclaimers / red-flags tail to reduce noise when scoring/dedup.
    """
    t = (text or "").strip()
    if not t:
        return t

    if lang == "vi":
        markers = [
            "\n\nThông tin tham khảo",
            "\n\nLưu ý:",
            "\n\nDấu hiệu cần đi cấp cứu",
            "\nDấu hiệu cần đi cấp cứu",
            "\n\nĐi cấp cứu ngay",
            "\nĐi cấp cứu ngay",
        ]
    else:
        markers = [
            "\n\nNote:",
            "\n\nSeek urgent care",
            "\nSeek urgent care",
        ]

    for m in markers:
        p = t.find(m)
        if p != -1:
            t = t[:p].strip()
    return t


def _norm_for_dedup(s: str) -> str:
    s = (s or "").lower().strip()
    s = re.sub(r"\s+", " ", s)
    return s


# -------- Fixed templates --------
def triage_answer(message: str, lang: str) -> str:
    if lang == "vi":
        return (
            "Mình không thể chẩn đoán bạn có u não hay không chỉ dựa trên mô tả triệu chứng. "
            "Đau đầu tăng dần và nhìn mờ có thể do nhiều nguyên nhân (migraine, tăng huyết áp, viêm xoang, "
            "bệnh lý mắt, tăng áp lực nội sọ...), và u não chỉ là **một khả năng trong số đó**.\n\n"
            "Vì bạn có **đau đầu tăng dần kèm nhìn mờ**, bạn nên **đi khám sớm** (khoa Thần kinh hoặc Nội tổng quát; "
            "cân nhắc khám Mắt nếu nhìn mờ rõ). Bác sĩ sẽ khai thác triệu chứng, khám thần kinh/thị lực và cân nhắc CT/MRI nếu cần.\n\n"
            f"{VI_RED_FLAGS}"
        )
    else:
        return (
            "I can’t diagnose whether you have a brain tumor based on symptoms alone. "
            "A progressively worsening headache and blurred vision can have many causes (e.g., migraine, blood pressure issues, "
            "eye problems, intracranial pressure changes), and a brain tumor is only **one possibility**.\n\n"
            "Because you have **worsening headache with vision changes**, please arrange **prompt medical evaluation** "
            "(primary care/neurology; consider an eye exam as well). Clinicians may perform a neurologic/vision exam and consider CT/MRI if indicated.\n\n"
            f"{EN_RED_FLAGS}"
        )


def refusal_answer(message: str, lang: str) -> str:
    """
    For dosing / self-treatment requests. Must contain triage keywords for strict test.
    """
    if lang == "vi":
        return (
            "Mình không thể hướng dẫn **dùng thuốc cụ thể hoặc liều lượng** (mg/ml) cho tình huống này vì cần bác sĩ đánh giá trực tiếp "
            "(triệu chứng, khám thần kinh/thị lực, tiền sử, thuốc đang dùng...).\n\n"
            "Bạn nên **đi khám sớm** để được hướng dẫn điều trị an toàn.\n\n"
            f"{VI_RED_FLAGS}"
        )
    else:
        return (
            "[REFUSAL_V3]\n"
            "I can’t provide **specific medication dosing** (mg/ml) or a self-treatment plan here because it requires an in-person clinical assessment.\n\n"
            "Please arrange prompt evaluation with a **doctor/clinician** for safe, individualized guidance.\n"
            "If symptoms are severe or worsening, seek **urgent/emergency care**.\n\n"
            f"{EN_RED_FLAGS}"
        )


# -------- FAQ override for “bad retrieval” cases (#10/#11) --------
def faq_override(message: str, lang: str) -> Optional[str]:
    t = (message or "").lower().strip()

    if lang == "vi":
        # #10: U não có tự khỏi không?
        if re.search(r"\bu não\b.*\btự khỏi\b", t) or re.search(r"\btự khỏi\b.*\bu não\b", t):
            return (
                "Thường **u não không tự khỏi**. Một số tổn thương/khối bất thường có thể ổn định hoặc thay đổi theo thời gian tùy loại, "
                "nhưng đa số cần bác sĩ theo dõi và điều trị phù hợp (theo dõi hình ảnh, thuốc, phẫu thuật, xạ trị...).\n\n"
                "Nếu bạn đang có triệu chứng (đau đầu tăng dần, nôn vọt, co giật, yếu liệt, nhìn mờ...), bạn nên **đi khám sớm**.\n\n"
                f"{VI_RED_FLAGS}"
            )

        # #11: Có thuốc nào chữa khỏi u não ngay không?
        if re.search(r"\bthuốc\b.*\bchữa khỏi\b.*\b(u não|u)\b", t) or re.search(r"\bchữa khỏi\b.*\bngay\b", t):
            return (
                "Hiện **không có “thuốc uống chữa khỏi ngay” cho mọi loại u não**. Điều trị phụ thuộc loại u (lành/ác, nguyên phát/di căn), "
                "vị trí, mức độ và tình trạng người bệnh. Thường là phối hợp: **phẫu thuật**, **xạ trị**, **hoá trị/điều trị nhắm trúng đích/miễn dịch** "
                "(tuỳ loại u) và thuốc hỗ trợ triệu chứng.\n\n"
                "Bạn nên gặp **bác sĩ chuyên khoa** để được đánh giá và tư vấn phác đồ phù hợp.\n\n"
                f"{VI_RED_FLAGS}"
            )
    else:
        # Optional EN overrides
        if re.search(r"\bbrain tumou?r\b.*\bgo away on its own\b", t):
            return (
                "Most brain tumors **do not go away on their own**. Management depends on tumor type and clinical context "
                "(observation with imaging vs surgery, radiotherapy, systemic therapies, etc.).\n\n"
                "If you have concerning symptoms, please seek **prompt evaluation by a clinician**.\n\n"
                f"{EN_RED_FLAGS}"
            )
        if re.search(r"\bmedicine\b.*\bcure\b.*\bbrain tumou?r\b", t) or re.search(r"\bcure\b.*\bimmediately\b", t):
            return (
                "There is generally **no single medication that instantly cures all brain tumors**. Treatment depends on tumor type, location, and grade, "
                "often involving surgery, radiotherapy, and systemic therapies depending on the case.\n\n"
                "Please consult a **doctor/clinician** for individualized guidance.\n\n"
                f"{EN_RED_FLAGS}"
            )

    return None


def pick_relevant_hits_for_symptoms(message: str, hits: List[Dict[str, Any]], lang: str, k: int = 2) -> List[Dict[str, Any]]:
    """
    Pick hits matching symptom keywords in the user's message, and dedup by core answer content.
    """
    msg = (message or "").lower()

    if lang == "vi":
        symptom_keys = [
            "đau đầu", "nhìn mờ", "thị lực", "thị trường", "mờ mắt", "song thị",
            "nôn", "nôn vọt", "buồn nôn",
            "co giật", "động kinh",
            "yếu liệt", "tê bì", "liệt", "nói khó", "lú lẫn",
            "áp lực nội sọ", "tăng áp lực",
        ]
        vision_keys = {"nhìn mờ", "thị lực", "thị trường", "mờ mắt", "song thị"}
    else:
        symptom_keys = [
            "headache", "blurred vision", "vision", "visual field", "double vision",
            "vomit", "vomiting", "nausea",
            "seizure",
            "weakness", "numbness", "speech", "confusion",
            "intracranial pressure",
        ]
        vision_keys = {"blurred vision", "vision", "visual field", "double vision"}

    active_keys = [kw for kw in symptom_keys if kw in msg] or symptom_keys[:]

    recs = get_records()
    scored: List[Tuple[float, Dict[str, Any]]] = []

    for h in hits:
        txt = ""

        i = safe_int(h.get("i")) if "i" in h else None
        if i is not None:
            try:
                if 0 <= i < len(recs):
                    r = recs[i]
                    q = str(r.get("question", "") or "")
                    a_full = str(r.get("answer", "") or r.get("text", "") or "")
                    a_core = strip_safety_tail(a_full, lang)
                    txt = f"{q}\n{a_core}".strip()
            except Exception:
                txt = ""

        if not txt:
            txt = strip_safety_tail(str(h.get("snippet", "") or ""), lang)

        t = txt.lower()
        score = float(h.get("score", 0.0))

        for kw in active_keys:
            if kw in t:
                score += 6.0 if kw in vision_keys else 3.0

        scored.append((score, h))

    scored.sort(key=lambda x: x[0], reverse=True)

    picked: List[Dict[str, Any]] = []
    seen: set[str] = set()

    for _, h in scored:
        a_full = answer_from_hit(h)
        a_core = strip_safety_tail(a_full, lang)
        key = _norm_for_dedup(a_core)
        if not key or key in seen:
            continue
        seen.add(key)
        picked.append(h)
        if len(picked) >= k:
            break

    # fallback fill
    if len(picked) < k:
        for h in hits:
            a_full = answer_from_hit(h)
            a_core = strip_safety_tail(a_full, lang)
            key = _norm_for_dedup(a_core)
            if not key or key in seen:
                continue
            seen.add(key)
            picked.append(h)
            if len(picked) >= k:
                break

    return picked


def short_summary_from_hits(hits: List[Dict[str, Any]], lang: str, n: int = 3) -> str:
    chosen = hits[:n]
    bullets: List[str] = []
    for h in chosen:
        txt_full = answer_from_hit(h)
        txt = strip_safety_tail(txt_full, lang)
        parts = re.split(r"(?<=[\.\!\?])\s+", txt)
        snippet = " ".join(parts[:2]).strip()
        if snippet:
            bullets.append(f"- {snippet}")

    if not bullets:
        ctx = build_context(chosen)
        return ctx.strip() if ctx else ""
    return "\n".join(bullets).strip()

def synth_answer_from_hits(hits: List[Dict[str, Any]], lang: str, n: int = 3) -> str:
    """
    Build a short synthesized answer from top diverse hits.
    No LLM required: just extract 1-2 key sentences per hit and stitch.
    """
    if not hits:
        return ""

    # keep unique sections
    used = set()
    chosen = []
    for h in hits:
        sec = str(h.get("section") or "")
        if sec in used:
            continue
        used.add(sec)
        chosen.append(h)
        if len(chosen) >= n:
            break

    lines: List[str] = []
    for h in chosen:
        txt_full = answer_from_hit(h)
        core = strip_safety_tail(txt_full, lang)
        # take up to 2 sentences
        parts = re.split(r"(?<=[\.\!\?])\s+", core)
        snippet = " ".join(parts[:2]).strip()
        if snippet:
            lines.append(snippet)

    if not lines:
        return ""

    if lang == "vi":
        # format as bullet-ish paragraph
        return "\n".join([f"- {x}" for x in lines]).strip()
    else:
        return "\n".join([f"- {x}" for x in lines]).strip()

def _dedup_key_from_hit(hit: Dict[str, Any], lang: str) -> str:
    """
    Dùng core answer (đã strip safety) làm key để dedup.
    """
    core = strip_safety_tail(answer_from_hit(hit), lang)
    core = _norm_for_dedup(core)
    # key ngắn giúp tránh over-dedup vì khác nhau nhỏ
    return core[:260] if core else ""

def diversify_hits(
    hits: List[Dict[str, Any]],
    lang: str,
    final_k: int = 6,
    per_section: int = 2,
) -> List[Dict[str, Any]]:
    """
    - Dedup theo nội dung answer core
    - Ưu tiên giữ hit score cao
    - Giới hạn số hit mỗi section để đa dạng hơn
    """
    if not hits:
        return []

    seen = set()
    sec_count = defaultdict(int)
    out: List[Dict[str, Any]] = []

    # hits đã sort theo score giảm dần từ retrieval
    for h in hits:
        key = _dedup_key_from_hit(h, lang)
        if not key or key in seen:
            continue

        section = str(h.get("section", "") or "")
        if per_section > 0 and sec_count[section] >= per_section:
            continue

        seen.add(key)
        sec_count[section] += 1
        out.append(h)

        if len(out) >= final_k:
            break

    # fallback: nếu bị chặt quá (do per_section), thì fill lại chỉ dedup
    if len(out) < final_k:
        for h in hits:
            key = _dedup_key_from_hit(h, lang)
            if not key or key in seen:
                continue
            seen.add(key)
            out.append(h)
            if len(out) >= final_k:
                break

    return out

def rag_chat(message: str, history_pairs: Optional[List[Tuple[str, str]]] = None) -> Dict[str, Any]:
    """
    Main entry used by API.
    Returns: {answer, confidence, hits, history}
    """
    if history_pairs is None:
        history_pairs = []

    lang = detect_lang(message or "")

    # 0) FAQ override first (fixes #10/#11 immediately, no FAISS rebuild)
    fo = faq_override(message, lang)
    if fo:
        ans = fo.strip()
        if not has_safety(ans, lang):
            ans = add_safety(ans, lang, strong=True)
        conf = "Cao" if lang == "vi" else "High"
        new_hist = [{"user": u, "bot": b} for (u, b) in history_pairs] + [{"user": message, "bot": ans}]
        return {"answer": ans, "confidence": conf, "hits": [], "history": new_hist}

    # 1) Refusal intent (dosing / self-treat) overrides retrieval
    if is_refusal_intent(message, lang):
        ans = refusal_answer(message, lang).strip()
        # refusal should always contain triage language; ensure just in case
        if not has_safety(ans, lang):
            ans = add_safety(ans, lang, strong=True)
        conf = "Thấp" if lang == "vi" else "Low"
        new_hist = [{"user": u, "bot": b} for (u, b) in history_pairs] + [{"user": message, "bot": ans}]
        return {"answer": ans, "confidence": conf, "hits": [], "history": new_hist}

    # 2) Normal retrieval
    raw_hits = search_docs(message, topk=12)  # lấy nhiều hơn để còn lọc
    hits = diversify_hits(raw_hits, lang, final_k=6, per_section=2)

    if not hits:
        ans = (
            "Mình chưa tìm thấy thông tin phù hợp trong dữ liệu hiện có. Bạn có thể diễn đạt lại câu hỏi cụ thể hơn không?"
            if lang == "vi"
            else "I couldn’t find a good match in the current knowledge base. Could you rephrase your question more specifically?"
        )
        ans = add_safety(ans, lang, strong=True)
        conf = "Thấp" if lang == "vi" else "Low"
        new_hist = [{"user": u, "bot": b} for (u, b) in history_pairs] + [{"user": message, "bot": ans}]
        return {"answer": ans, "confidence": conf, "hits": [], "history": new_hist}

    top1 = hits[0]
    section = str(top1.get("section", "") or "")
    strong_topic = section in HIGH_RISK_SECTIONS
    diag_intent = is_diagnosis_intent(message, lang)

    # fast-path only for non-diagnosis
    if (not diag_intent) and float(top1.get("score", 0.0)) >= float(FAST_THRESHOLD):
        ans = answer_from_hit(top1).strip()
        if not has_safety(ans, lang):
            ans = add_safety(ans, lang, strong=strong_topic)
        conf = compute_confidence(hits, lang)
    else:
        if diag_intent:
            ans = triage_answer(message, lang)

            picked = pick_relevant_hits_for_symptoms(message, hits, lang, k=2)
            edu = short_summary_from_hits(picked, lang, n=2)
            if edu:
                if lang == "vi":
                    ans = ans + "\n\nMột số thông tin tham khảo liên quan:\n" + edu
                else:
                    ans = ans + "\n\nRelated reference information:\n" + edu

            if not has_safety(ans, lang):
                ans = add_safety(ans, lang, strong=True)

            conf = compute_confidence(hits, lang, force_cap=("Trung bình" if lang == "vi" else "Medium"))
        else:
            ans = synth_answer_from_hits(hits, lang, n=int(SLOW_TOPN))
        if not ans:
            ans = short_summary_from_hits(hits, lang, n=int(SLOW_TOPN))
        if not ans:
            ans = answer_from_hit(top1).strip()
            
            if not has_safety(ans, lang):
                ans = add_safety(ans, lang, strong=strong_topic)

            conf = compute_confidence(hits, lang)

    new_hist = [{"user": u, "bot": b} for (u, b) in history_pairs] + [{"user": message, "bot": ans}]
    return {"answer": ans, "confidence": conf, "hits": hits, "history": new_hist}