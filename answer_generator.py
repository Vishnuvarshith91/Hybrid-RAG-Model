from __future__ import annotations

from config.settings import OLLAMA_CHAT_MODEL
from src.ollama_client import chat

MAX_CONTEXT_CHARS = 2200


def _compress_text(text: str, limit: int = 700) -> str:
    text = " ".join(text.split())
    return text[:limit]


def generate_answer(query: str, evidence: list[dict]) -> str:
    if not evidence:
        return "I could not find enough evidence in the knowledge base to answer that question."

    trimmed_blocks = []
    for i, item in enumerate(evidence[:3], start=1):
        chunk = _compress_text(item.get("text", ""), 700)
        source = item.get("source", "Unknown source")
        trimmed_blocks.append(f"[Source {i}: {source}]\n{chunk}")

    context = "\n\n".join(trimmed_blocks)[:MAX_CONTEXT_CHARS]

    prompt = f"""
You are a grounded question-answering assistant.

Answer the question using ONLY the evidence below.
If the evidence is insufficient, say so clearly.
Keep the answer concise and factual.
If possible, mention source numbers in the answer.

Question:
{query}

Evidence:
{context}

Final answer:
""".strip()

    return chat(OLLAMA_CHAT_MODEL, prompt)