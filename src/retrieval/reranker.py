"""
Phase 2.4 — Reranking.

After RRF fusion, send the top-N candidates through a relevance scorer
that judges each chunk against the actual question. Two backends:
  - "cross_encoder": sentence-transformers cross-encoder (local, fast, free)
  - "llm": LLM-as-judge (more accurate, costs a call per batch)

Keeps only the top TOP_K_FINAL after scoring.
"""
from typing import List

from src.config import settings
from src.llm import chat_json


_cross_encoder = None
_cross_encoder_failed = False


def _get_cross_encoder():
    """Load the model once (it used to be reloaded from disk on every question)."""
    global _cross_encoder, _cross_encoder_failed
    if _cross_encoder is None and not _cross_encoder_failed:
        try:
            from sentence_transformers import CrossEncoder
            _cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        except Exception as e:  # ImportError, or model download failed (offline)
            _cross_encoder_failed = True
            print(f"[reranker] cross-encoder unavailable ({e.__class__.__name__}: {e}) — "
                  "falling back to hybrid-fusion order. Run: pip install sentence-transformers")
    return _cross_encoder


def rerank_cross_encoder(query: str, candidates: List[dict], top_k: int = None) -> List[dict]:
    top_k = top_k or settings.TOP_K_FINAL
    model = _get_cross_encoder()
    if model is None:
        return candidates[:top_k]

    scores = model.predict([(query, c["text"]) for c in candidates])
    out = []
    for c, s in zip(candidates, scores):
        c = dict(c)  # don't mutate caller's dicts
        c["rerank_score"] = float(s)
        c["rerank_kind"] = "cross_encoder"
        out.append(c)
    return sorted(out, key=lambda c: c["rerank_score"], reverse=True)[:top_k]


def rerank_llm_judge(query: str, candidates: List[dict], top_k: int = None) -> List[dict]:
    """LLM-as-judge reranker: ask the model to score 0-10 relevance for each
    chunk in a single batched call, then sort and truncate."""
    top_k = top_k or settings.TOP_K_FINAL
    numbered = "\n\n".join(f"[{i}] {c['text'][:500]}" for i, c in enumerate(candidates))
    prompt = (
        f"Question: {query}\n\n"
        f"Below are {len(candidates)} candidate passages. Score each passage's relevance "
        f"to answering the question, from 0 (irrelevant) to 10 (directly answers it).\n\n"
        f"{numbered}\n\n"
        f'Respond ONLY with JSON: {{"scores": [<score for [0]>, <score for [1]>, ...]}}'
    )
    scores = chat_json(prompt, max_tokens=1024).get("scores") or []
    if len(scores) != len(candidates):  # malformed judge output -> keep fusion order
        return candidates[:top_k]
    out = []
    for c, s in zip(candidates, scores):
        c = dict(c)
        c["rerank_score"] = float(s)
        c["rerank_kind"] = "llm"
        out.append(c)
    return sorted(out, key=lambda c: c["rerank_score"], reverse=True)[:top_k]


def rerank(query: str, candidates: List[dict], method: str = "cross_encoder", top_k: int = None) -> List[dict]:
    if not candidates:
        return []
    if method == "llm":
        return rerank_llm_judge(query, candidates, top_k)
    return rerank_cross_encoder(query, candidates, top_k)
