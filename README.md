# Hybrid-RAG-Model
A complete local-first Streamlit implementation of an intelligent Retrieval-Augmented Generation (RAG) system  The application uses a  pipeline with query preprocessing, hybrid dense+sparse retrieval, neural re-ranking, optional Ollama-based query refinement, and grounded answer generation from a user-managed knowledge base.
# Hybrid RAG Streamlit App

A complete local-first Streamlit implementation of an intelligent Retrieval-Augmented Generation (RAG) system inspired by the paper **Enhanced Question Answering via Multi-Stage Search, AI Re-Ranking and Adaptive Queries**. The application uses a paper-aligned pipeline with query preprocessing, hybrid dense+sparse retrieval, neural re-ranking, optional Ollama-based query refinement, and grounded answer generation from a user-managed knowledge base. [file:1]

## Features

- Upload PDFs, DOCX, TXT, and MD files into a local knowledge base. [file:1]
- Persist raw files in `data/raw/` and retrieval indices in `indexes/`.
- Hybrid retrieval using dense semantic search and sparse BM25 keyword search. [file:1]
- Cross-encoder re-ranking over fused candidates to improve precision. [file:1]
- Confidence-based query refinement using Ollama when retrieval quality is low. [file:1]
- Grounded answer generation using only top-ranked passages. [file:1]
- Explainable UI with evidence viewer, source files, scores, and retrieval diagnostics. [file:1]
- Baseline mode toggle for comparing plain dense retrieval against the proposed multi-stage pipeline. [file:1]

## Project structure

```text
hybrid_rag_streamlit/
├── app.py
├── requirements.txt
├── .env.example
├── README.md
├── SETUP_GUIDE.md
├── config/
│   └── settings.py
├── data/
│   └── raw/
├── indexes/
├── pages/
│   ├── 1_Knowledge_Base.py
│   └── 2_Query_Chat.py
└── src/
    ├── __init__.py
    ├── answer_generator.py
    ├── chunking.py
    ├── confidence.py
    ├── embeddings.py
    ├── file_loader.py
    ├── ingest.py
    ├── kb_store.py
    ├── ollama_client.py
    ├── preprocessing.py
    ├── query_refiner.py
    ├── reranker.py
    ├── retrieval.py
    └── utils.py
```

## Pipeline

1. User uploads documents to the knowledge base.
2. Files are parsed, normalized, and chunked.
3. Embeddings are created and stored in FAISS.
4. Chunk text and metadata are stored for sparse retrieval and source tracing. [file:1]
5. User asks a question in the Query page.
6. Query preprocessing runs first. [file:1]
7. Dense and sparse retrieval run in parallel and their results are fused. [file:1]
8. A cross-encoder re-ranks top candidates. [file:1]
9. If confidence is low, Ollama rewrites the query and retrieval runs again. [file:1]
10. Ollama generates a final answer using only the top evidence chunks. [file:1]

## Run

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
streamlit run app.py
```

## Notes

This project is designed for local development and can work fully offline except for model downloads, depending on the models already available on the machine. The architecture follows the paper’s idea of combining hybrid retrieval, neural re-ranking, and adaptive query refinement rather than relying on a single-stage retriever. [file:1]
