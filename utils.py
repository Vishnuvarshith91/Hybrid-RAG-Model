from __future__ import annotations

import hashlib
from pathlib import Path


def file_sha1(path: str | Path) -> str:
    path = Path(path)
    h = hashlib.sha1()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            h.update(chunk)
    return h.hexdigest()


def normalize_whitespace(text: str) -> str:
    return ' '.join(text.replace('\x00', ' ').split())
