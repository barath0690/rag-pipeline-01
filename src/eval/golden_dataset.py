"""
Phase 4.1 — Golden Q&A dataset.

Load/save a hand-written set of question-answer pairs tied to specific
sections of your document corpus. Should include: straightforward lookups,
multi-hop questions, questions with no answer in the corpus, and ambiguous
questions. Aim for 50+ before relying on this for real evaluation.
"""
import json
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class GoldenQA:
    question: str
    golden_answer: str
    source_sections: List[str] = field(default_factory=list)  # expected source doc(s)/section(s)
    question_type: str = "lookup"  # "lookup" | "multi_hop" | "no_answer" | "ambiguous"
    notes: Optional[str] = None


SAMPLE_GOLDEN_SET: List[GoldenQA] = [
    GoldenQA(
        question="What embedding model does this project use?",
        golden_answer="text-embedding-3-small",
        source_sections=["tech_stack.md"],
        question_type="lookup",
    ),
    GoldenQA(
        question="How does the system combine dense and sparse retrieval results?",
        golden_answer="Via Reciprocal Rank Fusion (RRF), with configurable weighting "
                       "such as 0.7 dense / 0.3 sparse.",
        source_sections=["architecture.md"],
        question_type="lookup",
    ),
    GoldenQA(
        question="What happens if retrieval confidence is too low to answer a question?",
        golden_answer="The system returns a structured response describing what it found, "
                       "what it couldn't find, and which documents might be worth checking "
                       "manually, instead of hallucinating an answer.",
        source_sections=["architecture.md"],
        question_type="lookup",
    ),
    GoldenQA(
        question="How does the reranking step relate to the chunking strategy comparison?",
        golden_answer="They are independent stages: reranking narrows fused candidates to a "
                       "precise top-5 per query, while the chunking strategy comparison "
                       "evaluates which of the three chunking approaches produces the best "
                       "chunks overall across the eval suite.",
        source_sections=["architecture.md", "eval.md"],
        question_type="multi_hop",
    ),
    GoldenQA(
        question="What is the company's revenue for fiscal year 2030?",
        golden_answer="Not answerable from the indexed documentation.",
        source_sections=[],
        question_type="no_answer",
    ),
]


def save_golden_set(qas: List[GoldenQA], path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump([q.__dict__ for q in qas], f, indent=2)


def load_golden_set(path: str) -> List[GoldenQA]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [GoldenQA(**d) for d in data]
