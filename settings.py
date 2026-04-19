from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data" / "raw"
INDEX_DIR = BASE_DIR / "indexes"
INDEX_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "phi3:mini")
OLLAMA_REFINE_MODEL = os.getenv("OLLAMA_REFINE_MODEL", "phi3:mini")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

TOP_K_DENSE = int(os.getenv("TOP_K_DENSE", "6"))
TOP_K_SPARSE = int(os.getenv("TOP_K_SPARSE", "6"))
TOP_K_FUSED = int(os.getenv("TOP_K_FUSED", "8"))
TOP_K_RERANK = int(os.getenv("TOP_K_RERANK", "3"))
RERANK_POOL_SIZE = int(os.getenv("RERANK_POOL_SIZE", "8"))

REFINE_CONFIDENCE_THRESHOLD = float(os.getenv("REFINE_CONFIDENCE_THRESHOLD", "0.30"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "80"))

FAISS_INDEX_PATH = INDEX_DIR / "faiss.index"
CHUNKS_PATH = INDEX_DIR / "chunks.json"