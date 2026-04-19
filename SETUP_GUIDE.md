# Setup Guide

## Prerequisites

- Python 3.10+
- Ollama installed and running locally
- At least one Ollama chat model pulled, for example `llama3.1:8b`
- Enough RAM for sentence-transformers, FAISS, and the reranker model

## Ollama setup

```bash
ollama serve
ollama pull llama3.1:8b // phi3:Mini // qwen 3.5 // kimi
```

Optional smaller models can also work if the machine is constrained.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

## Environment configuration

Edit `.env` if needed:

- `OLLAMA_BASE_URL`: default local Ollama endpoint
- `OLLAMA_CHAT_MODEL`: model used for final grounded answers
- `OLLAMA_REFINE_MODEL`: model used for query rewriting
- `EMBEDDING_MODEL`: sentence-transformers model for dense retrieval
- `RERANK_MODEL`: cross-encoder for re-ranking
- retrieval and chunking hyperparameters

## Run app

```bash
streamlit run app.py
```

## Suggested workflow

1. Open the **Knowledge Base** page.
2. Upload documents or place them under `data/raw/`.
3. Click **Build / Refresh Index**.
4. Open the **Query Chat** page.
5. Ask questions and inspect evidence cards.

## Persistence model

- Raw files are stored in `data/raw/`
- Chunk metadata is stored in `indexes/chunks.json`
- BM25 corpus is derived from the chunk store
- Dense vectors are persisted in `indexes/faiss.index`

## Recommended demo setup

- Use `all-MiniLM-L6-v2` for embeddings
- Use `ms-marco-MiniLM-L-6-v2` for re-ranking
- Keep chunk size between 700 and 1000 characters
- Re-rank only top 20 to 50 candidates, consistent with the paper’s efficiency guidance. [file:1]
