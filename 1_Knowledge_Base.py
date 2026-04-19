from __future__ import annotations

import json
from pathlib import Path

import streamlit as st
from config.settings import DATA_DIR, CHUNKS_PATH, FAISS_INDEX_PATH
from src.ingestion import save_uploaded_files
from src.indexer import build_indexes

st.set_page_config(page_title="Knowledge Base", page_icon="📚", layout="wide")

st.markdown("""
<style>
.block-container {
    padding-top: 1.2rem;
    padding-bottom: 2rem;
}
.hero {
    padding: 1.35rem 1.35rem;
    border-radius: 24px;
    background: linear-gradient(135deg, #111827 0%, #1f2937 55%, #334155 100%);
    color: white;
    border: 1px solid rgba(255,255,255,0.08);
    margin-bottom: 1rem;
}
.panel {
    background: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 20px;
    padding: 1rem;
    box-shadow: 0 8px 24px rgba(15,23,42,0.05);
}
.soft {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 18px;
    padding: 1rem;
}
.metric-box {
    background: #0f172a;
    color: white;
    border-radius: 16px;
    padding: 0.9rem 1rem;
    text-align: center;
}
.metric-box h3 {
    margin-bottom: 0.25rem;
}
.file-pill {
    background: #eef2ff;
    border: 1px solid #c7d2fe;
    color: #3730a3;
    border-radius: 999px;
    padding: 0.3rem 0.7rem;
    display: inline-block;
    margin: 0.2rem 0.3rem 0.2rem 0;
    font-size: 0.9rem;
}
</style>
""", unsafe_allow_html=True)


def _safe_count_docs() -> int:
    raw_dir = Path(DATA_DIR)
    if not raw_dir.exists():
        return 0
    return len([p for p in raw_dir.iterdir() if p.is_file()])


def _safe_count_chunks() -> int:
    if not Path(CHUNKS_PATH).exists():
        return 0
    try:
        data = json.loads(Path(CHUNKS_PATH).read_text(encoding="utf-8"))
        return len(data)
    except Exception:
        return 0


def _index_exists() -> bool:
    return Path(FAISS_INDEX_PATH).exists()


st.title("📚 Knowledge Base")
st.caption("Upload documents, manage local knowledge, and build your hybrid RAG index.")

st.markdown("""
<div class="hero">
    <h3 style="margin-bottom:0.4rem;">Ingestion & Indexing Console</h3>
    <p style="margin-bottom:0;">
        Bring your own documents, convert them into searchable chunks, and prepare them for grounded retrieval.
    </p>
</div>
""", unsafe_allow_html=True)

doc_count = _safe_count_docs()
chunk_count = _safe_count_chunks()
index_ready = _index_exists()

k1, k2, k3 = st.columns(3)
with k1:
    st.markdown(f"""
    <div class="metric-box">
        <h3>{doc_count}</h3>
        <div>Stored Documents</div>
    </div>
    """, unsafe_allow_html=True)
with k2:
    st.markdown(f"""
    <div class="metric-box">
        <h3>{chunk_count}</h3>
        <div>Indexed Chunks</div>
    </div>
    """, unsafe_allow_html=True)
with k3:
    status_text = "Ready" if index_ready else "Not Built"
    st.markdown(f"""
    <div class="metric-box">
        <h3>{status_text}</h3>
        <div>FAISS Index Status</div>
    </div>
    """, unsafe_allow_html=True)

st.write("")

left, right = st.columns([1.2, 0.8])

with left:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.subheader("Upload files")
    uploaded_files = st.file_uploader(
        "Add files to the knowledge base",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
        help="Upload one or more PDF, DOCX, TXT, or Markdown files.",
    )

    up1, up2 = st.columns([1, 1])
    with up1:
        if st.button("Save uploaded files", type="primary", use_container_width=True):
            if not uploaded_files:
                st.warning("Please upload at least one file first.")
            else:
                saved = save_uploaded_files(uploaded_files)
                st.success(f"Saved {len(saved)} file(s) into the knowledge base.")
                st.rerun()

    with up2:
        if st.button("Build / Rebuild Index", use_container_width=True):
            with st.spinner("Chunking documents, generating embeddings, and building indexes..."):
                build_indexes()
            st.success("Knowledge base indexed successfully.")
            st.rerun()

    if uploaded_files:
        st.write("### Pending upload batch")
        for f in uploaded_files:
            st.markdown(f"<span class='file-pill'>{f.name}</span>", unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

with right:
    st.markdown("""
    <div class="soft">
        <h4>Best practice</h4>
        <ul>
            <li>Upload clean documents with readable text.</li>
            <li>Rebuild the index after adding new files.</li>
            <li>Use the Query Chat page after indexing is complete.</li>
            <li>Prefer Fast mode first if your machine is resource-constrained.</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

st.write("")

st.subheader("Stored knowledge files")
raw_dir = Path(DATA_DIR)
files = sorted([p for p in raw_dir.iterdir() if p.is_file()]) if raw_dir.exists() else []

if files:
    cols = st.columns(2)
    for idx, file_path in enumerate(files):
        with cols[idx % 2]:
            st.markdown(f"""
            <div class="panel">
                <h4 style="margin-bottom:0.3rem;">{file_path.name}</h4>
                <p style="margin-bottom:0;">Size: {round(file_path.stat().st_size / 1024, 2)} KB</p>
            </div>
            """, unsafe_allow_html=True)
else:
    st.info("No stored files found yet. Upload documents to start building your knowledge base.")

st.divider()

b1, b2 = st.columns(2)
with b1:
    if st.button("🔁 Refresh status", use_container_width=True):
        st.rerun()
with b2:
    if st.button("💬 Go to Query Chat", use_container_width=True):
        st.switch_page("pages/2_Query_Chat.py")