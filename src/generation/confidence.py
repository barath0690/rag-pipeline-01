"""
Phase 3.3 / 3.4 — Answer confidence scoring and graceful "I don't know" handling.

Scores: retrieval confidence, citation coverage, answer completeness.
If retrieval confidence is below threshold, we refuse to hallucinate and
instead return a structured "here's what I found / didn't find" response.
"""
import math
from dataclasses import dataclass, field
from typing import List

from src.config import settings
from src.generation.citation_verifier import ClaimCitation, citation_coverage
from src.llm import chat_json


@dataclass
class ConfidenceReport:
    retrieval_confidence: float
    citation_coverage: float
    completeness: float
    composite_score: float
    breakdown: dict = field(default_factory=dict)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, x))))


def retrieval_confidence(retrieved_chunks: List[dict]) -> float:
    """
    Confidence in [0,1] that the retrieved context can answer the question.

    Best signal available, in order:
      1. cross-encoder rerank score (logit -> sigmoid)   [method="cross_encoder"]
      2. LLM-judge rerank score (0-10 -> /10)            [method="llm"]
      3. dense cosine similarity                          [reranker unavailable]
      4. BM25-only hit                                    [weak: 0.3]

    We use the BEST chunk (plus a small bonus for the runner-ups) rather than the
    plain average: usually only 1-2 of the top-5 chunks are truly relevant, and
    averaging dragged good answers below the refusal threshold.
    (Old code: RRF fusion_score*10 is ~0.1 for ANY query, so the gate always
    refused to answer whenever the reranker was not installed.)
    """
    if not retrieved_chunks:
        return 0.0
    scores = []
    for c in retrieved_chunks:
        if "rerank_score" in c:
            if c.get("rerank_kind") == "llm":
                scores.append(max(0.0, min(1.0, c["rerank_score"] / 10.0)))
            else:
                scores.append(_sigmoid(c["rerank_score"]))
        elif "dense_score" in c:
            scores.append(max(0.0, min(1.0, c["dense_score"])))
        elif "score" in c and c.get("source_kind") != "sparse":
            scores.append(max(0.0, min(1.0, c["score"])))
        else:
            scores.append(0.3)
    scores.sort(reverse=True)
    best = scores[0]
    rest = scores[1:3]
    return min(1.0, 0.8 * best + 0.2 * (sum(rest) / len(rest) if rest else best))


def answer_completeness(question: str, answer: str) -> float:
    """LLM-judged: did the response address all parts of the question?"""
    prompt = (
        f"Question: {question}\n\nAnswer: {answer}\n\n"
        "On a scale of 0.0 to 1.0, how completely does the answer address every part "
        'of the question? Respond ONLY with JSON: {"completeness": <float 0-1>}'
    )
    parsed = chat_json(prompt)
    try:
        return max(0.0, min(1.0, float(parsed.get("completeness", 0.5))))
    except (TypeError, ValueError):
        return 0.5


def score_answer(
    question: str,
    answer: str,
    retrieved_chunks: List[dict],
    verified_claims: List[ClaimCitation],
) -> ConfidenceReport:
    r_conf = retrieval_confidence(retrieved_chunks)
    c_cov = citation_coverage(verified_claims)
    completeness = answer_completeness(question, answer)

    # Weighted composite — retrieval and citation quality matter most for a RAG system
    composite = 0.4 * r_conf + 0.35 * c_cov + 0.25 * completeness

    return ConfidenceReport(
        retrieval_confidence=r_conf,
        citation_coverage=c_cov,
        completeness=completeness,
        composite_score=composite,
        breakdown={
            "retrieval_confidence_weight": 0.4,
            "citation_coverage_weight": 0.35,
            "completeness_weight": 0.25,
        },
    )


def build_fallback_response(question: str, retrieved_chunks: List[dict]) -> dict:
    """Phase 3.4 — graceful 'I don't know' when retrieval confidence is too low."""
    sources_checked = sorted({c.get("metadata", {}).get("source", "unknown") for c in retrieved_chunks})
    return {
        "answer": (
            "I don't have enough confidently-relevant information in the indexed "
            "documents to answer this question reliably. Rather than guess, here's "
            "what I found and where you might look manually."
        ),
        "found": [
            {
                "source": c.get("metadata", {}).get("source"),
                "snippet": c["text"][:200],
            }
            for c in retrieved_chunks[:3]
        ],
        "documents_worth_checking": sources_checked,
        "confidence": "low",
    }
