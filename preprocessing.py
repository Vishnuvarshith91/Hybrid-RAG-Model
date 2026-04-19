from __future__ import annotations

import re

STOPWORDS = {
    'the', 'is', 'are', 'a', 'an', 'of', 'to', 'in', 'on', 'for', 'and', 'or', 'with', 'what', 'who', 'when', 'where', 'how'
}


def preprocess_query(query: str) -> dict:
    normalized = re.sub(r'\s+', ' ', query.strip())
    tokens = re.findall(r'[A-Za-z0-9]+', normalized.lower())
    keywords = [t for t in tokens if t not in STOPWORDS]
    return {
        'original': query,
        'normalized': normalized,
        'keywords': keywords,
        'intent': 'question_answering'
    }
