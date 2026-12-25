"""
Phase 1.3 / 2.2 — BM25 sparse keyword index, built over the SAME chunks
as the dense vector store so both indexes stay in sync.

Persisted as a simple pickle alongside the chunk id/text/metadata list.
"""
import pickle
import re
from typing import List, Optional

from rank_bm25 import BM25Okapi


def _tokenize(text: str) -> List[str]:
    # strip punctuation: "retrieval?" must match "retrieval" (split() did not)
    return re.findall(r"\w+", text.lower())


class BM25Index:
    def __init__(self):
        self.bm25: Optional[BM25Okapi] = None
        self.chunk_ids: List[str] = []
        self.chunk_texts: List[str] = []
        self.chunk_metadatas: List[dict] = []

    def build(self, chunk_ids: List[str], texts: List[str], metadatas: List[dict]):
        self.chunk_ids = chunk_ids
        self.chunk_texts = texts
        self.chunk_metadatas = metadatas
        tokenized = [_tokenize(t) for t in texts]
        # BM25Okapi raises ZeroDivisionError on an empty corpus
        self.bm25 = BM25Okapi(tokenized) if any(tokenized) else None

    def query(self, query_text: str, top_k: int = 10) -> List[dict]:
        if self.bm25 is None:
            return []
        scores = self.bm25.get_scores(_tokenize(query_text))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [
            {
                "chunk_id": self.chunk_ids[i],
                "text": self.chunk_texts[i],
                "metadata": self.chunk_metadatas[i],
                "score": float(scores[i]),
            }
            for i in ranked
            if scores[i] > 0
        ]

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump(
                {"ids": self.chunk_ids, "texts": self.chunk_texts, "metas": self.chunk_metadatas},
                f,
            )

    def load(self, path: str):
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.build(data["ids"], data["texts"], data["metas"])

    @classmethod
    def from_vector_store(cls, vector_store) -> "BM25Index":
        """Build a BM25 index directly from everything currently in the vector store,
        guaranteeing both indexes cover the identical chunk set."""
        raw = vector_store.all_chunks_raw()
        idx = cls()
        idx.build(raw["ids"], raw["documents"], raw["metadatas"])
        return idx
