"""
Chatbot UI for the RAG pipeline.

Run with:  streamlit run dashboard/chat.py

- Chat-style interface with conversation history
- Follow-up questions are rewritten into standalone questions before retrieval
  (the pipeline itself is stateless, so "what about its weights?" would
  otherwise search for nothing useful)
- Each answer shows a confidence badge, the sources used, and whether each
  cited claim was verified against the source text
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st

from src.llm import chat as llm_chat
from src.rag_pipeline import RAGPipeline

st.set_page_config(page_title="Docs Chatbot", page_icon="💬", layout="centered")


@st.cache_resource(show_spinner="Loading index and models...")
def load_pipeline() -> RAGPipeline:
    return RAGPipeline()


def rewrite_followup(question: str, history: list) -> str:
    """Turn a follow-up like 'and the weights?' into a standalone search query."""
    turns = [m for m in history if m["role"] in ("user", "assistant")][-6:]
    if not turns:
        return question
    convo = "\n".join(f"{m['role'].capitalize()}: {m['content'][:500]}" for m in turns)
    prompt = (
        "Given the conversation and the user's latest message, rewrite the latest message "
        "as a single standalone question that can be understood without the conversation. "
        "If it is already standalone, return it unchanged. Output ONLY the question.\n\n"
        f"Conversation:\n{convo}\n\nLatest message: {question}\n\nStandalone question:"
    )
    try:
        out = llm_chat([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=150)
        return out.strip().strip('"') or question
    except Exception:
        return question  # never block the chat because the rewrite failed


def confidence_badge(score: float) -> str:
    if score >= 0.75:
        return f"🟢 High confidence ({score:.2f})"
    if score >= 0.5:
        return f"🟡 Medium confidence ({score:.2f})"
    return f"🔴 Low confidence ({score:.2f})"


def render_details(meta: dict):
    """Sources + citation checks, shown under an assistant message."""
    if meta.get("rewritten"):
        st.caption(f"🔎 Searched for: *{meta['rewritten']}*")
    if meta.get("badge"):
        st.caption(meta["badge"])
    if meta.get("claims"):
        with st.expander("Citation check"):
            for c in meta["claims"]:
                icon = "✅" if c["supported"] else "⚠️"
                cites = "".join(f"[{i}]" for i in c["cited"])
                st.markdown(f"{icon} {c['claim']} {cites}")
    if meta.get("sources"):
        with st.expander(f"Sources ({len(meta['sources'])})"):
            for i, s in enumerate(meta["sources"], start=1):
                st.markdown(f"**[{i}] {Path(s['source']).name}**"
                            + (f" — _{s['heading']}_" if s["heading"] not in ("", "unknown") else ""))
                st.text(s["text"][:600] + ("…" if len(s["text"]) > 600 else ""))


# ---------------- sidebar ----------------
with st.sidebar:
    st.header("Settings")
    hybrid = st.toggle("Hybrid search (dense + keyword)", value=True)
    show_details = st.toggle("Show sources & citation checks", value=True)
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    try:
        pipe = load_pipeline()
        raw = pipe.vector_store.all_chunks_raw()
        sources = sorted({Path(m.get("source", "unknown")).name for m in raw["metadatas"]})
        st.divider()
        st.caption(f"📚 {len(sources)} document(s), {pipe.vector_store.count()} chunks")
        for s in sources:
            st.text(s)
    except Exception as e:
        st.error(f"Could not load index: {e}")

# ---------------- chat ----------------
st.title("💬 Docs Chatbot")
st.caption("Ask questions about your indexed documents. Answers are grounded in them, with citations.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and show_details:
            render_details(msg.get("meta", {}))

if prompt := st.chat_input("Ask something about your documents..."):
    history = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching and thinking..."):
                pipeline = load_pipeline()
                standalone = rewrite_followup(prompt, history)
                resp = pipeline.ask(standalone, hybrid=hybrid)

            meta = {
                "rewritten": standalone if standalone != prompt else None,
                "badge": (f"⚠️ Not enough relevant information found" if resp.is_fallback
                          else confidence_badge(resp.confidence.composite_score) if resp.confidence else None),
                "claims": [{"claim": c.claim, "cited": c.cited_indices, "supported": bool(c.supported)}
                           for c in resp.verified_claims],
                "sources": [{"source": c.get("metadata", {}).get("source", "unknown"),
                             "heading": c.get("metadata", {}).get("section_heading", ""),
                             "text": c["text"]} for c in resp.retrieved_chunks],
            }
            answer = resp.answer
            if resp.is_fallback and resp.fallback_payload:
                docs = resp.fallback_payload.get("documents_worth_checking") or []
                if docs:
                    answer += "\n\n**Documents worth checking manually:** " + ", ".join(
                        Path(d).name for d in docs)
            st.markdown(answer)
            if show_details:
                render_details(meta)
            st.session_state.messages.append({"role": "assistant", "content": answer, "meta": meta})
        except Exception as e:
            err = f"Sorry, something went wrong: `{e}`"
            st.error(err)
            st.session_state.messages.append({"role": "assistant", "content": err, "meta": {}})