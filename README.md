# Brain Tumor Medical Support Chatbot (VI/EN) — RAG + (optional) Fine-tune

> ⚠️ **Medical safety**: This project is for **education/support**, not diagnosis. Always advise users to seek a clinician for emergencies (worsening headache, seizures, weakness, altered consciousness, etc.).

## 1) Data → JSONL (chunks) for RAG
Input CSVs (you uploaded):
- `brain_tumor_chatbot_training_VI_clean_dedup.csv`
- `brain_tumor_chatbot_training_EN_dedup.csv`

Run:
```bash
python scripts/00_preprocess_to_jsonl.py   --vi /mnt/data/brain_tumor_chatbot_training_VI_clean_dedup.csv   --en /mnt/data/brain_tumor_chatbot_training_EN_dedup.csv   --out data/brain_docs.jsonl
```

## 2) Build FAISS index
```bash
python scripts/01_build_faiss.py   --jsonl data/brain_docs.jsonl   --index data/brain_docs.faiss   --meta data/meta_index.jsonl   --model intfloat/multilingual-e5-small
```

## 3) Run API
```bash
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Test:
```bash
curl -X POST http://localhost:8000/api/chat -H "Content-Type: application/json" \
  -d '{"message":"U não là gì?","history":[]}'
```

## 4) Optional fine-tune (LoRA) for faster answers
Fine-tune does NOT magically speed inference; it helps you:
- use a **smaller model** that answers many questions without long context,
- reduce RAG dependency,
- improve style/safety/consistency.

Create SFT dataset:
```bash
python scripts/02_make_sft_dataset.py \
  --vi /mnt/data/brain_tumor_chatbot_training_VI_clean_dedup.csv \
  --en /mnt/data/brain_tumor_chatbot_training_EN_dedup.csv \
  --out data/sft_chat.jsonl
```

Train LoRA (GPU):
```bash
python scripts/03_finetune_lora.py \
  --base_model Qwen/Qwen2.5-1.5B-Instruct \
  --data data/sft_chat.jsonl \
  --out_dir outputs/lora_brain_med \
  --epochs 2
```

Then load the base model + LoRA adapter for inference (see script comments).
