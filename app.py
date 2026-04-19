from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="Hybrid RAG Studio",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.block-container {
    padding-top: 1.2rem;
    padding-bottom: 2rem;
}
.hero {
    padding: 1.5rem 1.5rem;
    border-radius: 24px;
    background: linear-gradient(135deg, #020617 0%, #0f172a 50%, #1e293b 100%);
    color: white;
    border: 1px solid rgba(255,255,255,0.08);
    margin-bottom: 1rem;
}
.glass {
    background: rgba(255,255,255,0.72);
    border: 1px solid rgba(15,23,42,0.08);
    border-radius: 20px;
    padding: 1rem 1rem;
    box-shadow: 0 10px 30px rgba(15,23,42,0.06);
}
.dark-card {
    background: #111827;
    color: white;
    border-radius: 18px;
    padding: 1rem;
}
.feature-card {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 18px;
    padding: 1rem;
    height: 100%;
}
.big-number {
    font-size: 1.8rem;
    font-weight: 700;
    margin-bottom: 0.2rem;
}
.small-muted {
    color: #475569;
    font-size: 0.95rem;
}
.cta-row button {
    width: 100%;
}
</style>
""", unsafe_allow_html=True)

st.title("🧠 Hybrid RAG Studio")
st.caption("Multi-stage retrieval, neural re-ranking, adaptive query refinement, and grounded QA in one clean Streamlit workspace.")

st.markdown("""
<div class="hero">
    <h2 style="margin-bottom:0.45rem;">Build, index, and query your own knowledge base</h2>
    <p style="margin-bottom:0.2rem;">
        Upload documents, create a searchable hybrid index, and ask evidence-grounded questions with a premium local RAG workflow.
    </p>
</div>
""", unsafe_allow_html=True)

m1, m2, m3 = st.columns(3)
with m1:
    st.markdown("""
    <div class="dark-card">
        <div class="big-number">Dense + Sparse</div>
        <div>Hybrid retrieval improves recall and lexical coverage.</div>
    </div>
    """, unsafe_allow_html=True)
with m2:
    st.markdown("""
    <div class="dark-card">
        <div class="big-number">Cross-Encoder</div>
        <div>Neural reranking improves evidence precision before generation.</div>
    </div>
    """, unsafe_allow_html=True)
with m3:
    st.markdown("""
    <div class="dark-card">
        <div class="big-number">Ollama Ready</div>
        <div>Run locally with smaller models for practical, grounded answers.</div>
    </div>
    """, unsafe_allow_html=True)

st.write("")

c1, c2 = st.columns([1.2, 1])
with c1:
    st.markdown("""
    <div class="glass">
        <h3 style="margin-bottom:0.6rem;">What this app does</h3>
        <ul>
            <li>Uploads and stores documents into a local knowledge base.</li>
            <li>Builds hybrid retrieval indexes for semantic and keyword search.</li>
            <li>Uses re-ranking to select stronger evidence passages.</li>
            <li>Answers user questions from retrieved context instead of free hallucination.</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown("""
    <div class="glass">
        <h3 style="margin-bottom:0.6rem;">Recommended flow</h3>
        <ol>
            <li>Open <b>Knowledge Base</b> and upload files.</li>
            <li>Build the index from your documents.</li>
            <li>Open <b>Query Chat</b> and ask grounded questions.</li>
        </ol>
    </div>
    """, unsafe_allow_html=True)

st.write("")

f1, f2, f3 = st.columns(3)
with f1:
    st.markdown("""
    <div class="feature-card">
        <h4>Knowledge Ingestion</h4>
        <p class="small-muted">Upload PDF, DOCX, TXT, and other text-heavy files into your local knowledge store.</p>
    </div>
    """, unsafe_allow_html=True)
with f2:
    st.markdown("""
    <div class="feature-card">
        <h4>Evidence-First QA</h4>
        <p class="small-muted">Surface top chunks, scores, and grounded answers for transparent RAG behavior.</p>
    </div>
    """, unsafe_allow_html=True)
with f3:
    st.markdown("""
    <div class="feature-card">
        <h4>Fast or Accurate</h4>
        <p class="small-muted">Switch between lower-latency execution and deeper retrieval plus reranking.</p>
    </div>
    """, unsafe_allow_html=True)

st.write("")
cta1, cta2 = st.columns(2)
with cta1:
    if st.button("📚 Open Knowledge Base", use_container_width=True, type="primary"):
        st.switch_page("pages/1_Knowledge_Base.py")
with cta2:
    if st.button("💬 Open Query Chat", use_container_width=True):
        st.switch_page("pages/2_Query_Chat.py")

st.divider()

with st.expander("System Overview", expanded=False):
    st.markdown("""
- **Frontend layer:** clean Streamlit experience for upload, indexing, and question answering.
- **Retrieval layer:** dense semantic search + sparse keyword retrieval.
- **Re-ranking layer:** cross-encoder reranks fused candidates.
- **Adaptive refinement:** query rewriting triggers only when confidence is low.
- **Generation layer:** final answer is produced from selected evidence only.
""")