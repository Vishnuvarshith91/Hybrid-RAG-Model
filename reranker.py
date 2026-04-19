from __future__ import annotations

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import streamlit as st
from sentence_transformers import CrossEncoder
from config.settings import RERANK_MODEL


@st.cache_resource(show_spinner=False)
def get_reranker() -> CrossEncoder:
    return CrossEncoder(
        RERANK_MODEL,
        max_length=256,
    )


def rerank(query: str, candidates: list[dict], top_k: int = 3) -> list[dict]:
    if not candidates:
        return []

    model = get_reranker()
    pairs = [(query, item["text"][:700]) for item in candidates]

    scores = model.predict(
        pairs,
        batch_size=8,
        show_progress_bar=False,
    )

    rescored = []
    for item, score in zip(candidates, scores):
        enriched = dict(item)
        enriched["rerank_score"] = float(score)
        rescored.append(enriched)

    rescored.sort(key=lambda x: x["rerank_score"], reverse=True)
    return rescored[:top_k]