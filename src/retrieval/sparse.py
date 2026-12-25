"""Phase 2.2 — Sparse (BM25) retrieval, catches exact keyword matches
that semantic search can miss (function names, config keys, error codes)."""
from typing import List

from src.config import settings
from src.indexing.bm25_index import BM25Index


def sparse_retrieve(query: str, bm25_index: BM25Index, top_k: int = None) -> List[dict]:
    top_k = top_k or settings.TOP_K_SPARSE
    return bm25_index.query(query, top_k=top_k)
