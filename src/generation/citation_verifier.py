"""
Phase 3.2 — Citation verification.

Parses the model's citations, splits the answer into claim/citation pairs,
and sends each pair to an LLM-as-judge to confirm the cited chunk actually
supports the claim. Flags unsupported citations. This is the quality layer
most RAG systems skip entirely.
"""
import re
from dataclasses import dataclass
from typing import List

from src.generation.generator import _CITE_RE, extract_citations
from src.llm import chat_json


@dataclass
class ClaimCitation:
    claim: str
    cited_indices: List[int]
    supported: bool = None
    judge_reasoning: str = ""


def split_claims(answer_text: str) -> List[ClaimCitation]:
    """Split the answer into sentences and pair each with its citations."""
    sentences = re.split(r"(?<=[.!?])\s+", answer_text)
    claims = []
    for s in sentences:
        indices = extract_citations(s)
        if indices:
            clean = _CITE_RE.sub("", s).strip()
            if clean:
                claims.append(ClaimCitation(claim=clean, cited_indices=indices))
    return claims


def verify_claim(claim: ClaimCitation, chunks: List[dict]) -> ClaimCitation:
    """Ask an LLM-as-judge whether the cited chunk(s) actually support the claim."""
    cited_texts = []
    for idx in claim.cited_indices:
        if 1 <= idx <= len(chunks):
            cited_texts.append(f"[{idx}] {chunks[idx - 1]['text']}")
    if not cited_texts:  # model cited a block number that doesn't exist
        claim.supported = False
        claim.judge_reasoning = "Cited a context block that does not exist."
        return claim
    context = "\n\n".join(cited_texts)

    prompt = (
        f"Claim: \"{claim.claim}\"\n\n"
        f"Cited source text:\n{context}\n\n"
        "Does the cited source text support this claim? Respond ONLY with JSON: "
        '{"supported": true/false, "reasoning": "<one sentence>"}'
    )
    parsed = chat_json(prompt)
    claim.supported = bool(parsed.get("supported", False))
    claim.judge_reasoning = parsed.get("reasoning", "")
    return claim


def verify_all_citations(answer_text: str, chunks: List[dict]) -> List[ClaimCitation]:
    claims = split_claims(answer_text)
    return [verify_claim(c, chunks) for c in claims]


def citation_coverage(verified_claims: List[ClaimCitation]) -> float:
    """Percentage of claims whose citations were verified as supported."""
    if not verified_claims:
        return 1.0  # no citable claims made -> nothing to penalize
    supported = sum(1 for c in verified_claims if c.supported)
    return supported / len(verified_claims)
