from __future__ import annotations

import streamlit as st
from config.settings import (
    REFINE_CONFIDENCE_THRESHOLD,
    TOP_K_DENSE,
    TOP_K_SPARSE,
    TOP_K_FUSED,
    TOP_K_RERANK,
    RERANK_POOL_SIZE,
)
from src.answer_generator import generate_answer
from src.confidence import estimate_confidence
from src.preprocessing import preprocess_query
from src.query_refiner import refine_query
from src.reranker import rerank
from src.retrieval import dense_retrieve, sparse_retrieve, fuse_results

st.set_page_config(page_title="Query Chat", page_icon="💬", layout="wide")

st.markdown("""
<style>
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}
.query-hero {
    padding: 1.2rem 1.2rem;
    border-radius: 18px;
    background: linear-gradient(135deg, #0f172a 0%, #111827 45%, #1e293b 100%);
    color: white;
    border: 1px solid rgba(255,255,255,0.08);
    margin-bottom: 1rem;
}
.info-card {
    padding: 1rem;
    border-radius: 16px;
    background: #f8fafc;
    border: 1px solid #e2e8f0;
}
.answer-card {
    padding: 1rem 1rem;
    border-radius: 16px;
    background: #ffffff;
    border: 1px solid #e5e7eb;
}
.metric-card {
    padding: 0.8rem 1rem;
    border-radius: 14px;
    background: #111827;
    color: white;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)

st.title("💬 Query Chat")
st.caption("Ask grounded questions against your indexed knowledge base.")

st.markdown("""
<div class="query-hero">
    <h3 style="margin-bottom:0.4rem;">Hybrid RAG Query Console</h3>
    <p style="margin-bottom:0;">
        Dense + sparse retrieval, neural re-ranking, optional query refinement, and grounded answer generation.
    </p>
</div>
""", unsafe_allow_html=True)

top1, top2, top3 = st.columns([1, 1, 1])
with top1:
    baseline_mode = st.toggle("Baseline mode", value=False, help="Dense retrieval only")
with top2:
    show_debug = st.toggle("Show diagnostics", value=True)
with top3:
    mode = st.radio("Execution mode", ["Fast", "Accurate"], horizontal=True)

if mode == "Fast":
    dense_k = min(TOP_K_DENSE, 6)
    sparse_k = min(TOP_K_SPARSE, 6)
    fused_k = min(TOP_K_FUSED, 8)
    rerank_pool = min(RERANK_POOL_SIZE, 8)
    rerank_top_k = min(TOP_K_RERANK, 3)
    mode_note = "Fast mode reduces retrieval pool size, reranking load, and answer context for lower latency."
else:
    dense_k = max(TOP_K_DENSE, 8)
    sparse_k = max(TOP_K_SPARSE, 8)
    fused_k = max(TOP_K_FUSED, 12)
    rerank_pool = max(RERANK_POOL_SIZE, 15)
    rerank_top_k = max(TOP_K_RERANK, 5)
    mode_note = "Accurate mode keeps more candidates for deeper reranking and stronger evidence coverage."

st.info(mode_note)

query = st.text_input("Ask a question", placeholder="Example: What are the main contributions of the paper?")

if st.button("Run Pipeline", type="primary", use_container_width=False) and query:
    with st.spinner("Running retrieval and grounded generation..."):
        prep = preprocess_query(query)

        dense = dense_retrieve(prep["normalized"], dense_k)
        sparse = [] if baseline_mode else sparse_retrieve(prep["normalized"], sparse_k)
        fused = dense if baseline_mode else fuse_results(dense, sparse, fused_k)

        reranked = rerank(prep["normalized"], fused[:rerank_pool], rerank_top_k)
        confidence = estimate_confidence(reranked)

        refined_query = None
        final_evidence = reranked

        if not baseline_mode and confidence < REFINE_CONFIDENCE_THRESHOLD:
            refined_query = refine_query(query, reranked)
            dense2 = dense_retrieve(refined_query, dense_k)
            sparse2 = sparse_retrieve(refined_query, sparse_k)
            fused2 = fuse_results(dense2, sparse2, fused_k)
            reranked2 = rerank(refined_query, fused2[:rerank_pool], rerank_top_k)
            conf2 = estimate_confidence(reranked2)

            if conf2 >= confidence:
                final_evidence = reranked2
                confidence = conf2

        answer = generate_answer(refined_query or prep["normalized"], final_evidence)

    st.write("")
    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(f"""
        <div class="metric-card">
            <h4>Confidence</h4>
            <p style="font-size:1.2rem;">{confidence:.3f}</p>
        </div>
        """, unsafe_allow_html=True)
    with m2:
        st.markdown(f"""
        <div class="metric-card">
            <h4>Evidence Used</h4>
            <p style="font-size:1.2rem;">{len(final_evidence)}</p>
        </div>
        """, unsafe_allow_html=True)
    with m3:
        st.markdown(f"""
        <div class="metric-card">
            <h4>Mode</h4>
            <p style="font-size:1.2rem;">{mode}</p>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.subheader("Answer")
    st.markdown(f"""
    <div class="answer-card">
        {answer}
    </div>
    """, unsafe_allow_html=True)

    if refined_query:
        st.info(f"Refined query used: {refined_query}")

    st.subheader("Top Evidence")
    for i, item in enumerate(final_evidence, start=1):
        source_name = item.get("source_file", "Unknown source")
        chunk_index = item.get("chunk_index", "NA")
        with st.expander(f"{i}. {source_name} | chunk {chunk_index}"):
            st.write(item.get("text", ""))
            st.caption(
                f"dense={item.get('dense_score', 0):.4f} | "
                f"sparse={item.get('sparse_score', 0):.4f} | "
                f"rrf={item.get('rrf', 0):.4f} | "
                f"rerank={item.get('rerank_score', 0):.4f}"
            )

    if show_debug:
        with st.expander("Pipeline diagnostics", expanded=False):
            st.json(
                {
                    "preprocessing": prep,
                    "baseline_mode": baseline_mode,
                    "mode": mode,
                    "dense_hits": len(dense),
                    "sparse_hits": len(sparse),
                    "fused_hits": len(fused),
                    "reranked_hits": len(final_evidence),
                    "refined_query": refined_query,
                    "confidence_threshold": REFINE_CONFIDENCE_THRESHOLD,
                    "final_confidence": confidence,
                    "dense_k": dense_k,
                    "sparse_k": sparse_k,
                    "fused_k": fused_k,
                    "rerank_pool": rerank_pool,
                    "rerank_top_k": rerank_top_k,
                }
            )
else:
    st.markdown("""
    <div class="info-card">
        <h4>How to use</h4>
        <ul>
            <li>Ask a question grounded in the uploaded knowledge base.</li>
            <li>Use <b>Fast</b> mode for quicker responses on low-resource machines.</li>
            <li>Use <b>Accurate</b> mode when you want stronger retrieval and re-ranking depth.</li>
            <li>Turn on diagnostics to inspect retrieval stages and confidence values.</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)