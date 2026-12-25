"""
Phase 1.2 — Configurable chunking strategies.

Three switchable strategies:
  1. fixed:      fixed-size character splitting with overlap (baseline)
  2. structure:  recursive splitting by section headers (structure-aware)
  3. semantic:   splits on topic boundaries using embedding similarity

Every chunk tracks which strategy produced it, so results are comparable
in the eval framework (Phase 4).
"""
import re
import hashlib
from dataclasses import dataclass, field
from typing import List

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.ingestion.loaders import LoadedDocument


@dataclass
class Chunk:
    chunk_id: str
    text: str
    source: str
    chunk_index: int
    section_heading: str
    chunking_strategy: str
    char_count: int
    metadata: dict = field(default_factory=dict)


def _make_chunk(text: str, source: str, index: int, heading: str, strategy: str) -> Chunk:
    return Chunk(
        # deterministic: re-indexing the same text upserts instead of duplicating
        chunk_id=hashlib.sha1(f"{strategy}|{source}|{index}|{text.strip()}".encode("utf-8")).hexdigest(),
        text=text.strip(),
        source=source,
        chunk_index=index,
        section_heading=heading or "unknown",
        chunking_strategy=strategy,
        char_count=len(text.strip()),
    )


def chunk_fixed_size(doc: LoadedDocument, chunk_size: int = 800, overlap: int = 150) -> List[Chunk]:
    """Baseline: fixed-size character windows with overlap."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    pieces = splitter.split_text(doc.text)
    return [
        _make_chunk(p, doc.source, i, heading="", strategy="fixed")
        for i, p in enumerate(pieces)
        if p.strip()
    ]


_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$", re.MULTILINE)


def chunk_structure_aware(doc: LoadedDocument, max_chunk_size: int = 1200) -> List[Chunk]:
    """
    Split on section headers first (## Heading), then recursively split any
    section that's still too big. Keeps semantically-titled sections intact.
    """
    raw = doc.metadata.get("raw_markdown", doc.text)
    matches = list(_HEADING_RE.finditer(raw))

    sections = []
    if not matches:
        sections.append(("unknown", raw))
    else:
        # text before first heading
        if matches[0].start() > 0:
            sections.append(("intro", raw[: matches[0].start()]))
        for i, m in enumerate(matches):
            heading = m.group(2).strip()
            start = m.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(raw)
            sections.append((heading, raw[start:end]))

    splitter = RecursiveCharacterTextSplitter(chunk_size=max_chunk_size, chunk_overlap=100)
    chunks = []
    idx = 0
    for heading, body in sections:
        body = body.strip()
        if not body:
            continue
        if len(body) <= max_chunk_size:
            chunks.append(_make_chunk(body, doc.source, idx, heading, "structure"))
            idx += 1
        else:
            for piece in splitter.split_text(body):
                if piece.strip():
                    chunks.append(_make_chunk(piece, doc.source, idx, heading, "structure"))
                    idx += 1
    return chunks


def chunk_semantic(doc: LoadedDocument, embed_fn, similarity_threshold: float = 0.75,
                    max_chunk_size: int = 1500) -> List[Chunk]:
    """
    Split into sentences, embed each, and cut a new chunk whenever cosine
    similarity between consecutive sentences drops below the threshold
    (i.e. topic shift detected). embed_fn: List[str] -> np.ndarray [n, dim]
    """
    sentences = re.split(r"(?<=[.!?])\s+", doc.text)
    sentences = [s.strip() for s in sentences if s.strip()]
    if len(sentences) <= 1:
        return [_make_chunk(doc.text, doc.source, 0, "", "semantic")] if doc.text.strip() else []

    embeddings = embed_fn(sentences)
    embeddings = np.array(embeddings)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1e-8
    normed = embeddings / norms

    sims = np.sum(normed[:-1] * normed[1:], axis=1)  # cosine sim between consecutive sentences

    chunks_raw = []
    current = [sentences[0]]
    current_len = len(sentences[0])
    for i, sim in enumerate(sims):
        next_sentence = sentences[i + 1]
        topic_shift = sim < similarity_threshold
        too_long = current_len + len(next_sentence) > max_chunk_size
        if topic_shift or too_long:
            chunks_raw.append(" ".join(current))
            current = [next_sentence]
            current_len = len(next_sentence)
        else:
            current.append(next_sentence)
            current_len += len(next_sentence)
    if current:
        chunks_raw.append(" ".join(current))

    return [
        _make_chunk(c, doc.source, i, "", "semantic")
        for i, c in enumerate(chunks_raw)
        if c.strip()
    ]


STRATEGIES = {
    "fixed": chunk_fixed_size,
    "structure": chunk_structure_aware,
    "semantic": chunk_semantic,  # requires embed_fn kwarg
}
