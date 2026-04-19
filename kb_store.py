from __future__ import annotations

import json
from pathlib import Path
import faiss
import numpy as np
from config.settings import CHUNKS_PATH, FAISS_INDEX_PATH


def save_chunks(chunks: list[dict]):
    CHUNKS_PATH.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding='utf-8')


def load_chunks() -> list[dict]:
    if not CHUNKS_PATH.exists():
        return []
    return json.loads(CHUNKS_PATH.read_text(encoding='utf-8'))


def save_faiss(vectors):
    vectors = np.asarray(vectors, dtype='float32')
    if len(vectors) == 0:
        return
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    faiss.write_index(index, str(FAISS_INDEX_PATH))


def load_faiss():
    if not FAISS_INDEX_PATH.exists():
        return None
    return faiss.read_index(str(FAISS_INDEX_PATH))
