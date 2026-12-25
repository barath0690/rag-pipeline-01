"""
Phase 4.2 — Automated eval metrics, run on every pipeline change.

  - answer_correctness:   LLM-as-judge against the golden answer
  - faithfulness:         are all claims grounded in retrieved context?
  - retrieval_relevance:  were the right chunks retrieved?
  - citation_accuracy:    do citations actually support the claims they're attached to?
"""
from dataclasses import dataclass

from src.generation.citation_verifier import citation_coverage, verify_all_citations
from src.eval.golden_dataset import GoldenQA
from src.llm import chat_json
from src.rag_pipeline import RAGResponse


@dataclass
class EvalResult:
    question: str
    question_type: str
    answer_correctness: float
    faithfulness: float
    retrieval_relevance: float
    citation_accuracy: float
    predicted_answer: str
    golden_answer: str


def _llm_judge_score(prompt: str) -> float:
    try:
        return max(0.0, min(1.0, float(chat_json(prompt).get("score", 0.0))))
    except (TypeError, ValueError):
        return 0.0


def answer_correctness(predicted: str, golden: str, question: str) -> float:
    prompt = (
        f"Question: {question}\nGolden answer: {golden}\nPredicted answer: {predicted}\n\n"
        "Score how correct the predicted answer is compared to the golden answer, from 0.0 "
        '(completely wrong/contradictory) to 1.0 (fully correct). Respond ONLY with JSON: '
        '{"score": <float>}'
    )
    return _llm_judge_score(prompt)


def faithfulness(answer: str, retrieved_chunks: list) -> float:
    """What fraction of claims are actually grounded in the retrieved context
    (vs. fabricated / outside knowledge)?"""
    claims = verify_all_citations(answer, retrieved_chunks)
    return citation_coverage(claims)


def retrieval_relevance(retrieved_chunks: list, golden: GoldenQA) -> float:
    """Fraction of expected source sections that appear among the retrieved chunks' sources."""
    if not golden.source_sections:
        return 1.0  # no-answer questions: nothing to retrieve correctly
    retrieved_sources = {c.get("metadata", {}).get("source", "") for c in retrieved_chunks}
    hits = sum(
        1 for expected in golden.source_sections
        if any(expected in src for src in retrieved_sources)
    )
    return hits / len(golden.source_sections)


def citation_accuracy(answer: str, retrieved_chunks: list) -> float:
    claims = verify_all_citations(answer, retrieved_chunks)
    return citation_coverage(claims)


def evaluate_single(golden: GoldenQA, response: RAGResponse) -> EvalResult:
    # Reuse the claims the pipeline already verified instead of paying for the
    # same LLM-judge calls twice (once for faithfulness, once for citation_accuracy).
    if response.is_fallback:
        # Refusal: right for no-answer questions, wrong otherwise. No claims to verify.
        refused_ok = 1.0 if golden.question_type == "no_answer" else 0.0
        faith = cite = 1.0
        correctness = refused_ok
    else:
        claims = response.verified_claims or verify_all_citations(response.answer, response.retrieved_chunks)
        faith = cite = citation_coverage(claims)
        correctness = answer_correctness(response.answer, golden.golden_answer, golden.question)
    return EvalResult(
        question=golden.question,
        question_type=golden.question_type,
        answer_correctness=correctness,
        faithfulness=faith,
        retrieval_relevance=retrieval_relevance(response.retrieved_chunks, golden),
        citation_accuracy=cite,
        predicted_answer=response.answer,
        golden_answer=golden.golden_answer,
    )
