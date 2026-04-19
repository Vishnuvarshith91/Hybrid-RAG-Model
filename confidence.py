from __future__ import annotations


def estimate_confidence(reranked: list[dict]) -> float:
    if not reranked:
        return 0.0
    top = reranked[0].get('rerank_score', 0.0)
    second = reranked[1].get('rerank_score', 0.0) if len(reranked) > 1 else 0.0
    margin = max(0.0, top - second)
    conf = min(1.0, max(0.0, 0.55 * sigmoid_like(top) + 0.45 * margin))
    return round(conf, 4)


def sigmoid_like(x: float) -> float:
    return x / (1.0 + abs(x))
