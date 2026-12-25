"""
Phase 5.2 — Streamlit query dashboard.

Ask questions and see: the generated answer with citations, retrieved
chunks ranked by relevance, confidence scores by dimension, and a toggle
to compare hybrid vs. dense-only retrieval side by side.

Run with: streamlit run dashboard/app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st

from src.rag_pipeline import RAGPipeline

st.set_page_config(page_title="RAG Pipeline Dashboard", layout="wide")
st.title("🔍 Hybrid RAG Query Dashboard")


@st.cache_resource
def load_pipeline():
    return RAGPipeline()


pipeline = load_pipeline()

question = st.text_input("Ask a question about your indexed documents:")
compare_mode = st.checkbox("Compare hybrid vs. dense-only retrieval", value=False)

if st.button("Ask") and question:
    with st.spinner("Retrieving and generating..."):
        if compare_mode:
            col1, col2 = st.columns(2)
            hybrid_response = pipeline.ask(question, hybrid=True)
            dense_response = pipeline.ask(question, hybrid=False)

            with col1:
                st.subheader("Hybrid (dense + sparse)")
                st.write(hybrid_response.answer)
                if hybrid_response.confidence:
                    st.metric("Composite confidence", f"{hybrid_response.confidence.composite_score:.2f}")

            with col2:
                st.subheader("Dense-only")
                st.write(dense_response.answer)
                if dense_response.confidence:
                    st.metric("Composite confidence", f"{dense_response.confidence.composite_score:.2f}")
        else:
            response = pipeline.ask(question, hybrid=True)

            st.subheader("Answer")
            if response.is_fallback:
                st.warning(response.answer)
            else:
                st.write(response.answer)

            if response.confidence:
                st.subheader("Confidence Breakdown")
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Retrieval", f"{response.confidence.retrieval_confidence:.2f}")
                c2.metric("Citation coverage", f"{response.confidence.citation_coverage:.2f}")
                c3.metric("Completeness", f"{response.confidence.completeness:.2f}")
                c4.metric("Composite", f"{response.confidence.composite_score:.2f}")

            st.subheader("Retrieved Chunks")
            for i, chunk in enumerate(response.retrieved_chunks, start=1):
                score = chunk.get("rerank_score", chunk.get("fusion_score", chunk.get("score", 0)))
                with st.expander(f"[{i}] {chunk.get('metadata', {}).get('source', 'unknown')} — score {score:.3f}"):
                    st.write(chunk["text"])

st.sidebar.header("Indexed Documents")
try:
    raw = pipeline.vector_store.all_chunks_raw()
    sources = sorted({m.get("source", "unknown") for m in raw["metadatas"]})
    st.sidebar.write(f"{len(sources)} document(s), {pipeline.vector_store.count()} chunks")
    for s in sources:
        st.sidebar.text(s)
except Exception as e:
    st.sidebar.error(f"Could not load index: {e}")
