import json
from pathlib import Path

PATH = Path(r"D:\Brain-Tumor-Classification-and-segmentation-main\KLTN\brain_tumor_chatbot_project\scripts\data\processed\rag\sft_chat.jsonl")
N = 5

def get_msg(msgs, role):
    for m in msgs:
        if m.get("role") == role:
            return m.get("content", "")
    return ""

def main():
    if not PATH.exists():
        raise FileNotFoundError(f"Không thấy file: {PATH}")

    with PATH.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if i > N:
                break
            ex = json.loads(line)
            msgs = ex.get("messages", [])

            sys = get_msg(msgs, "system")
            user = get_msg(msgs, "user")
            asst = get_msg(msgs, "assistant")

            print(f"\n===== SAMPLE #{i} =====")
            print("id:", ex.get("id"))
            print("language:", ex.get("language"))
            print("category:", ex.get("category"))
            print("reference:", ex.get("reference"))
            print("\n[SYSTEM]\n", sys)
            print("\n[USER]\n", user)
            print("\n[ASSISTANT]\n", asst)

if __name__ == "__main__":
    main()
