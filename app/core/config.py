import os
from pathlib import Path

# Project root = folder containing this file's grandparent (app/)
BASE_ROOT = Path(__file__).resolve().parents[2]  # trỏ về KLTN
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_ROOT / "scripts" /"data"))

RAG_DIR = Path(os.getenv("RAG_DIR", DATA_DIR / "processed" / "rag"))

# ✅ Default to AUG artifacts
# ✅ Default to AUG artifacts (core-embed)
INDEX_PATH = Path(os.getenv("INDEX_PATH", RAG_DIR / "brain_docs_aug_dedup.faiss"))
META_PATH  = Path(os.getenv("META_PATH",  RAG_DIR / "meta_index_aug_dedup.jsonl"))
JSONL_PATH = Path(os.getenv("JSONL_PATH", RAG_DIR / "brain_docs_aug_dedup.jsonl"))

# Embedding model (must match the one used to build FAISS)
EMBED_MODEL_NAME = os.getenv("EMBED_MODEL_NAME", "intfloat/multilingual-e5-small")

# Optional LLM backend (fast local) - set to a GGUF file for llama.cpp
LLM_GGUF_PATH = os.getenv("LLM_GGUF_PATH", "")

# Runtime knobs
TOPK = int(os.getenv("TOPK", "6"))
MAX_CONTEXT_CHARS = int(os.getenv("MAX_CONTEXT_CHARS", "1100"))

# ✅ 2-stage answering
FAST_THRESHOLD = float(os.getenv("FAST_THRESHOLD", "0.86"))  # top1 score >= threshold => return record answer directly
SLOW_TOPN = int(os.getenv("SLOW_TOPN", "3"))                 # when not confident, summarize from top N hits
