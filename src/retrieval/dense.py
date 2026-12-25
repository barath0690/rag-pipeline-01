"""Phase 2.1 — Dense retrieval over the vector store."""
from typing import List

from src.config import settings
from src.indexing.vector_store import VectorStore


def dense_retrieve(query: str, vector_store: VectorStore, top_k: int = None) -> List[dict]:
    top_k = top_k or settings.TOP_K_DENSE
    return vector_store.query(query, top_k=top_k)
