from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np
from docx import Document
from pypdf import PdfReader

from config.settings import CHUNKS_PATH, DATA_DIR, FAISS_INDEX_PATH
from src.chunking import chunk_text
from src.embeddings import embed_texts


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


def _read_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    pages = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:
            pages.append("")
    return "\n".join(pages).strip()


def _read_docx(path: Path) -> str:
    doc = Document(str(path))
    return "\n".join(p.text for p in doc.paragraphs).strip()


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore").strip()


def read_document(path: Path) -> str:
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        return _read_pdf(path)
    if suffix == ".docx":
        return _read_docx(path)
    if suffix in {".txt", ".md"}:
        return _read_text(path)

    return ""


def collect_documents() -> list[dict]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    documents: list[dict] = []

    for file_path in sorted(DATA_DIR.iterdir()):
        if not file_path.is_file():
            continue
        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        text = read_document(file_path)
        if not text:
            continue

        documents.append(
            {
                "source_file": file_path.name,
                "text": text,
            }
        )

    return documents


def build_indexes() -> dict:
    documents = collect_documents()

    all_chunks: list[dict] = []
    chunk_counter = 0

    for doc in documents:
        chunks = chunk_text(doc["text"])
        for idx, chunk in enumerate(chunks):
            cleaned = " ".join(chunk.split()).strip()
            if not cleaned:
                continue

            all_chunks.append(
                {
                    "chunk_id": f"chunk_{chunk_counter}",
                    "source_file": doc["source_file"],
                    "chunk_index": idx,
                    "text": cleaned,
                }
            )
            chunk_counter += 1

    if not all_chunks:
        if Path(CHUNKS_PATH).exists():
            Path(CHUNKS_PATH).unlink(missing_ok=True)
        if Path(FAISS_INDEX_PATH).exists():
            Path(FAISS_INDEX_PATH).unlink(missing_ok=True)

        return {
            "documents": 0,
            "chunks": 0,
            "index_created": False,
        }

    texts = [chunk["text"] for chunk in all_chunks]
    embeddings = np.asarray(embed_texts(texts), dtype="float32")

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    Path(CHUNKS_PATH).parent.mkdir(parents=True, exist_ok=True)
    with open(CHUNKS_PATH, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    faiss.write_index(index, str(FAISS_INDEX_PATH))

    return {
        "documents": len(documents),
        "chunks": len(all_chunks),
        "index_created": True,
    }