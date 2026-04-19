from __future__ import annotations

from pathlib import Path
import fitz
from docx import Document
from pypdf import PdfReader
from .utils import normalize_whitespace

SUPPORTED_EXTENSIONS = {'.pdf', '.docx', '.txt', '.md'}


def load_text(path: str | Path) -> str:
    path = Path(path)
    ext = path.suffix.lower()
    if ext == '.pdf':
        try:
            doc = fitz.open(path)
            text = '\n'.join(page.get_text() for page in doc)
            if text.strip():
                return normalize_whitespace(text)
        except Exception:
            pass
        reader = PdfReader(str(path))
        text = '\n'.join(page.extract_text() or '' for page in reader.pages)
        return normalize_whitespace(text)
    if ext == '.docx':
        doc = Document(str(path))
        return normalize_whitespace('\n'.join(p.text for p in doc.paragraphs))
    if ext in {'.txt', '.md'}:
        return normalize_whitespace(path.read_text(encoding='utf-8', errors='ignore'))
    raise ValueError(f'Unsupported file type: {ext}')
