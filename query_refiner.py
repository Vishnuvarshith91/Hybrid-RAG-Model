from __future__ import annotations

from config.settings import OLLAMA_REFINE_MODEL
from .ollama_client import chat


def refine_query(original_query: str, retrieved_context: list[dict]) -> str:
    context_preview = '\n'.join(f"- {c['text'][:220]}" for c in retrieved_context[:3])
    prompt = f'''Rewrite the user question for better retrieval.
Keep it concise, specific, and faithful.
Do not answer the question.

Original question: {original_query}

Weak retrieved context preview:
{context_preview}

Return only the improved search query.'''
    refined = chat(OLLAMA_REFINE_MODEL, prompt)
    return refined or original_query
