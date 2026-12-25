"""Phase 3.1 — Grounded answer generation. Supports OpenAI or Anthropic."""
import re
from typing import List

from src.generation.prompt import build_generation_messages
from src.llm import chat


def generate_answer(question: str, chunks: List[dict]) -> str:
    """Returns the raw model answer text, with inline [n] citations."""
    messages = build_generation_messages(question, chunks)
    return chat(messages, temperature=0.1, max_tokens=1024)


_CITE_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def extract_citations(answer_text: str) -> List[int]:
    """Extract all [n] / [n, m] citation indices referenced in the answer (1-indexed)."""
    out = set()
    for group in _CITE_RE.findall(answer_text):
        out.update(int(n) for n in re.findall(r"\d+", group))
    return sorted(out)
