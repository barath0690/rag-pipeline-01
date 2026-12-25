"""
Phase 1.3 — ChromaDB-backed dense vector store.

Stores each chunk with metadata: source document, chunk index, section
heading, chunking strategy, and character count.
"""
from typing import List, Optional

import chromadb

from src.config import settings
from src.ingestion.chunkers import Chunk
from src.indexing.embeddings import embed_texts, embed_query


class VectorStore:
    def __init__(self, persist_dir: str = None, collection_name: str = None):
        persist_dir = persist_dir or settings.CHROMA_PERSIST_DIR
        collection_name = collection_name or settings.CHROMA_COLLECTION
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=collection_name, metadata={"hnsw:space": "cosine"}
        )

    def add_chunks(self, chunks: List[Chunk], embeddings: Optional[List[List[float]]] = None):
        if not chunks:
            return
        if embeddings is None:
            embeddings = embed_texts([c.text for c in chunks])
        self.collection.upsert(
            ids=[c.chunk_id for c in chunks],
            embeddings=embeddings,
            documents=[c.text for c in chunks],
            metadatas=[
                {
                    "source": c.source,
                    "chunk_index": c.chunk_index,
                    "section_heading": c.section_heading,
                    "chunking_strategy": c.chunking_strategy,
                    "char_count": c.char_count,
                }
                for c in chunks
            ],
        )

    def query(self, query_text: str, top_k: int = 10) -> List[dict]:
        query_embedding = embed_query(query_text)
        n = self.collection.count()
        if n == 0:
            return []
        result = self.collection.query(query_embeddings=[query_embedding],
                                       n_results=min(top_k, n))
        return self._format_results(result)

    def all_chunk_texts(self) -> List[str]:
        """Fetch every stored document text — used to build the BM25 index."""
        data = self.collection.get(include=["documents"])
        return data["documents"]

    def all_embeddings(self) -> List[List[float]]:
        """Stored embeddings, so dedup doesn't need to re-embed (re-pay for) the whole index."""
        data = self.collection.get(include=["embeddings"])
        embs = data["embeddings"]
        return [] if embs is None else [list(map(float, e)) for e in embs]

    def reset(self):
        """Delete and recreate the collection (used by seed_index.py --reset)."""
        name = self.collection.name
        self.client.delete_collection(name)
        self.collection = self.client.get_or_create_collection(
            name=name, metadata={"hnsw:space": "cosine"})

    def all_chunks_raw(self) -> dict:
        return self.collection.get(include=["documents", "metadatas"])

    @staticmethod
    def _format_results(result) -> List[dict]:
        out = []
        ids = result["ids"][0]
        docs = result["documents"][0]
        metas = result["metadatas"][0]
        dists = result["distances"][0]
        for i in range(len(ids)):
            out.append({
                "chunk_id": ids[i],
                "text": docs[i],
                "metadata": metas[i],
                "score": 1 - dists[i],  # cosine distance -> similarity
            })
        return out

    def count(self) -> int:
        return self.collection.count()
