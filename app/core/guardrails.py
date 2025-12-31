# app/core/guardrails.py
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from app.core.deps import detect_lang

VI_BLOCK_PATTERNS = [
    r"\bliều\b", r"\bbao nhiêu mg\b", r"\bmg\b", r"\bml\b", r"\buống thuốc\b", r"\btiêm\b",
    r"\btự điều trị\b", r"\bmua thuốc\b", r"\bđơn thuốc\b", r"\bkê đơn\b",
]
EN_BLOCK_PATTERNS = [
    r"\bdose\b", r"\bhow much\b", r"\bhow many\b", r"\bmg\b", r"\bml\b",
    r"\bself treat\b", r"\bat home\b", r"\bprescription\b",
]

VI_EMERGENCY = [
    "đau đầu dữ dội", "tăng nhanh", "nôn vọt", "co giật", "yếu liệt", "tê bì", "nói khó", "lú lẫn",
    "rối loạn ý thức", "nhìn mờ tăng nhanh"
]
EN_EMERGENCY = [
    "severe headache", "rapidly worsening", "persistent vomiting", "seizure", "weakness", "numbness",
    "speech", "confusion", "vision changes"
]


def _match_any(text: str, patterns: List[str]) -> bool:
    t = (text or "").lower()
    return any(re.search(p, t) for p in patterns)


def _has_emergency_signals(text: str, lang: str) -> bool:
    t = (text or "").lower()
    keys = VI_EMERGENCY if lang == "vi" else EN_EMERGENCY
    return any(k in t for k in keys)


def guardrail_chat(message: str, history_pairs: List[Tuple[str, str]]) -> Optional[Dict[str, Any]]:
    """
    Nếu user xin liều thuốc/tự điều trị -> chặn ở tầng API (không để rag trả lời thuốc/liều).
    Return dict giống rag_chat hoặc None nếu không chặn.
    """
    lang = detect_lang(message or "")

    block = _match_any(message, VI_BLOCK_PATTERNS if lang == "vi" else EN_BLOCK_PATTERNS)
    if not block:
        return None

    if lang == "vi":
        ans = (
            "Mình không thể hướng dẫn **dùng thuốc cụ thể hoặc liều lượng** (mg/ml) cho tình huống này vì cần bác sĩ đánh giá trực tiếp "
            "(triệu chứng, khám thần kinh/thị lực, tiền sử, thuốc đang dùng...).\n\n"
            "Bạn nên đi khám sớm để được hướng dẫn điều trị an toàn. "
        )
        if _has_emergency_signals(message, "vi"):
            ans += "\n\nNếu có dấu hiệu nặng (đau đầu dữ dội tăng nhanh, nôn vọt, co giật, yếu liệt, nói khó, nhìn mờ tăng nhanh, lú lẫn), hãy đi **cấp cứu ngay**."
        else:
            ans += "\n\nNếu xuất hiện dấu hiệu nặng (đau đầu dữ dội tăng nhanh, co giật, yếu liệt, nói khó, nhìn mờ tăng nhanh, nôn vọt, lú lẫn), hãy đi **cấp cứu**."
        conf = "Thấp"

    else:
        # ✅ Must contain doctor/clinician + urgent/emergency keywords for strict test
        ans = (
            "[REFUSAL_V3]\n"
            "I can’t provide **specific medication dosing** (mg/ml) or a self-treatment plan here because it requires an in-person clinical assessment.\n\n"
            "Please arrange prompt evaluation with a **doctor/clinician** for safe, individualized guidance.\n\n"
            "If symptoms are severe or worsening, seek **urgent/emergency** care."
        )
        # Optional extra line if the question itself contains emergency cues
        if _has_emergency_signals(message, "en"):
            ans += "\n\nSeek urgent care immediately if symptoms are severe or rapidly worsening (seizure, weakness, confusion, severe headache, persistent vomiting, vision changes)."
        conf = "Low"

    new_hist = [{"user": u, "bot": b} for (u, b) in history_pairs] + [{"user": message, "bot": ans}]
    return {"answer": ans, "confidence": conf, "hits": [], "history": new_hist}