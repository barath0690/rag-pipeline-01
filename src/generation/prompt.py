"""Phase 3.1 — Grounded generation prompt construction."""
from typing import List

SYSTEM_PROMPT = """You are a documentation assistant. Answer the user's question using ONLY the \
numbered context blocks provided below. Follow these rules strictly:

1. Cite every factual claim with a bracketed reference to the context block it came from, e.g. [1], [2].
2. If multiple blocks support a claim, cite all of them, e.g. [1][3].
3. Do NOT use any knowledge outside the provided context.
4. If the context does not contain enough information to answer the question (fully or partially), \
say so explicitly rather than guessing or filling gaps with general knowledge.
5. Be concise and directly answer what was asked."""


def build_context_blocks(chunks: List[dict]) -> str:
    blocks = []
    for i, c in enumerate(chunks, start=1):
        source = c.get("metadata", {}).get("source", "unknown")
        heading = c.get("metadata", {}).get("section_heading", "")
        header = f"[{i}] (source: {source}" + (f", section: {heading})" if heading else ")")
        blocks.append(f"{header}\n{c['text']}")
    return "\n\n".join(blocks)


def build_generation_messages(question: str, chunks: List[dict]) -> List[dict]:
    context = build_context_blocks(chunks)
    user_content = f"Context:\n\n{context}\n\nQuestion: {question}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
