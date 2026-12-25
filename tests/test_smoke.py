"""
Smoke tests for components that don't require live API keys:
loaders, chunkers, fusion math, citation parsing.

Run with: pytest tests/test_smoke.py -v
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ingestion.chunkers import chunk_fixed_size, chunk_structure_aware
from src.ingestion.loaders import LoadedDocument, load_document
from src.retrieval.fusion import reciprocal_rank_fusion
from src.generation.generator import extract_citations
from src.generation.citation_verifier import split_claims
from src.indexing.dedup import filter_duplicates


def test_load_markdown(tmp_path):
    f = tmp_path / "doc.md"
    f.write_text("# Heading\n\nSome content here.")
    doc = load_document(str(f))
    assert doc is not None
    assert doc.doc_type == "markdown"
    assert "Some content here" in doc.text


def test_chunk_fixed_size():
    doc = LoadedDocument(source="test.txt", text="word " * 500, doc_type="text")
    chunks = chunk_fixed_size(doc, chunk_size=200, overlap=20)
    assert len(chunks) > 1
    assert all(c.chunking_strategy == "fixed" for c in chunks)


def test_chunk_structure_aware():
    md_text = "# Section A\ncontent a\n\n# Section B\ncontent b"
    doc = LoadedDocument(source="test.md", text=md_text, doc_type="markdown",
                          metadata={"raw_markdown": md_text})
    chunks = chunk_structure_aware(doc)
    headings = {c.section_heading for c in chunks}
    assert "Section A" in headings
    assert "Section B" in headings


def test_rrf_fusion():
    dense = [{"chunk_id": "a", "text": "x"}, {"chunk_id": "b", "text": "y"}]
    sparse = [{"chunk_id": "b", "text": "y"}, {"chunk_id": "c", "text": "z"}]
    fused = reciprocal_rank_fusion(dense, sparse)
    ids = [f["chunk_id"] for f in fused]
    # "b" appears in both lists so should rank first
    assert ids[0] == "b"
    assert set(ids) == {"a", "b", "c"}


def test_extract_citations():
    text = "This is supported [1]. This too [2][3]. Repeated [1]."
    assert extract_citations(text) == [1, 2, 3]


def test_split_claims():
    text = "Claim one is here [1]. Claim two here [2]. No citation here."
    claims = split_claims(text)
    assert len(claims) == 2
    assert claims[0].cited_indices == [1]
    assert claims[1].cited_indices == [2]


def test_dedup_filter():
    existing = [[1.0, 0.0, 0.0]]
    new = [[1.0, 0.0, 0.001], [0.0, 1.0, 0.0]]  # first near-duplicate, second distinct
    keep, dup = filter_duplicates(new, existing, threshold=0.95)
    assert 0 in dup
    assert 1 in keep


def test_citation_formats():
    assert extract_citations("A [1, 3]. B [2].") == [1, 2, 3]


def test_chunk_ids_are_deterministic():
    doc = LoadedDocument(source="t.txt", text="hello world " * 100, doc_type="text")
    a = [c.chunk_id for c in chunk_fixed_size(doc)]
    b = [c.chunk_id for c in chunk_fixed_size(doc)]
    assert a == b


def test_retrieval_confidence_gate():
    from src.generation.confidence import retrieval_confidence
    from src.config import settings
    # Fusion-only chunk (no reranker): old code scored this ~0.1 -> always refused
    fused = [{"fusion_score": 0.0115, "dense_score": 0.82, "score": 0.82}]
    assert retrieval_confidence(fused) >= settings.MIN_RETRIEVAL_CONFIDENCE
    assert retrieval_confidence([{"rerank_score": 7.0}]) > 0.9       # relevant cross-encoder hit
    assert retrieval_confidence([{"rerank_score": -9.0}]) < 0.35     # irrelevant -> refuse
    assert retrieval_confidence([]) == 0.0


def test_bm25_ignores_punctuation_and_empty_corpus():
    from src.indexing.bm25_index import BM25Index
    idx = BM25Index()
    idx.build([], [], [])                                   # must not crash
    assert idx.query("anything") == []
    idx.build(["a", "b", "c", "d"],
              ["Dense retrieval works.", "Cats sleep.", "Dogs bark.", "Birds fly."], [{}] * 4)
    assert idx.query("retrieval?")[0]["chunk_id"] == "a"
