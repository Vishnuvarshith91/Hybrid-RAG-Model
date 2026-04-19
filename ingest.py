from __future__ import annotations

from pathlib import Path
from config.settings import DATA_DIR, CHUNK_SIZE, CHUNK_OVERLAP
from .chunking import chunk_text
from .embeddings import embed_texts
from .file_loader import load_text, SUPPORTED_EXTENSIONS
from .kb_store import save_chunks, save_faiss
from .utils import file_sha1


def ingest_directory() -> dict:
    files = [p for p in Path(DATA_DIR).glob('**/*') if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS]
    all_chunks = []
    for file_path in files:
        text = load_text(file_path)
        chunks = chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP)
        for idx, chunk in enumerate(chunks):
            all_chunks.append({
                'chunk_id': f'{file_path.name}-{idx}',
                'source_file': file_path.name,
                'source_path': str(file_path),
                'file_hash': file_sha1(file_path),
                'chunk_index': idx,
                'text': chunk,
            })
    vectors = embed_texts([c['text'] for c in all_chunks]) if all_chunks else []
    save_chunks(all_chunks)
    if len(all_chunks):
        save_faiss(vectors)
    return {
        'files': len(files),
        'chunks': len(all_chunks)
    }
