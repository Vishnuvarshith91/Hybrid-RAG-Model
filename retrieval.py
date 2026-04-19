from __future__ import annotations

from collections import defaultdict
import re

import numpy as np
import streamlit as st
from rank_bm25 import BM25Okapi

from .embeddings import embed_texts
from .kb_store import load_chunks, load_faiss


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text.lower())


@st.cache_data(show_spinner=False)
def _get_chunks():
    return load_chunks()


@st.cache_resource(show_spinner=False)
def _get_faiss_index():
    return load_faiss()


@st.cache_resource(show_spinner=False)
def _get_bm25():
    chunks = _get_chunks()
    if not chunks:
        return None
    corpus = [_tokenize(chunk.get("text", "")) for chunk in chunks]
    return BM25Okapi(corpus)


def dense_retrieve(query: str, top_k: int = 6) -> list[dict]:
    chunks = _get_chunks()
    index = _get_faiss_index()

    if not chunks or index is None:
        return []

    qv = np.asarray(embed_texts([query]), dtype="float32")
    scores, ids = index.search(qv, top_k)

    results = []
    for score, idx in zip(scores[0], ids[0]):
        if idx == -1:
            continue

        item = dict(chunks[int(idx)])
        item["dense_score"] = float(score)
        results.append(item)

    return results


def sparse_retrieve(query: str, top_k: int = 6) -> list[dict]:
    chunks = _get_chunks()
    bm25 = _get_bm25()

    if not chunks or bm25 is None:
        return []

    tokenized_query = _tokenize(query)
    scores = bm25.get_scores(tokenized_query)
    top_ids = np.argsort(scores)[::-1][:top_k]

    results = []
    for idx in top_ids:
        item = dict(chunks[int(idx)])
        item["sparse_score"] = float(scores[idx])
        results.append(item)

    return results


def fuse_results(
    dense_results: list[dict],
    sparse_results: list[dict],
    top_k: int = 8,
) -> list[dict]:
    merged = defaultdict(dict)

    for rank, item in enumerate(dense_results, start=1):
        cid = item["chunk_id"]
        merged[cid].update(item)
        merged[cid]["rrf"] = merged[cid].get("rrf", 0.0) + 1.0 / (60 + rank)

    for rank, item in enumerate(sparse_results, start=1):
        cid = item["chunk_id"]
        merged[cid].update(item)
        merged[cid]["rrf"] = merged[cid].get("rrf", 0.0) + 1.0 / (60 + rank)

    fused = sorted(merged.values(), key=lambda x: x.get("rrf", 0.0), reverse=True)
    return fused[:top_k]