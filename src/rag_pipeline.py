"""
The full end-to-end RAG pipeline, wiring together every phase:

  query -> dense retrieval + sparse retrieval -> RRF fusion -> rerank
        -> [confidence gate] -> generation -> citation verification
        -> confidence scoring -> final response
"""
from dataclasses import dataclass, field
from typing import List, Optional

from src.config import settings
from src.generation.citation_verifier import ClaimCitation, verify_all_citations
from src.generation.confidence import (
    ConfidenceReport, build_fallback_response, retrieval_confidence, score_answer,
)
from src.generation.generator import generate_answer
from src.indexing.bm25_index import BM25Index
from src.indexing.vector_store import VectorStore
from src.retrieval.dense import dense_retrieve
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.reranker import rerank
from src.retrieval.sparse import sparse_retrieve


@dataclass
class RAGResponse:
    question: str
    answer: str
    retrieved_chunks: List[dict]
    verified_claims: List[ClaimCitation] = field(default_factory=list)
    confidence: Optional[ConfidenceReport] = None
    is_fallback: bool = False
    fallback_payload: Optional[dict] = None


class RAGPipeline:
    def __init__(self, vector_store: VectorStore = None, bm25_index: BM25Index = None,
                 rerank_method: str = "cross_encoder", verify_citations: bool = True):
        self.vector_store = vector_store or VectorStore()
        self.bm25_index = bm25_index or BM25Index.from_vector_store(self.vector_store)
        self.rerank_method = rerank_method
        self.verify_citations = verify_citations

    def refresh_bm25(self):
        """Call after adding new chunks to the vector store to keep BM25 in sync."""
        self.bm25_index = BM25Index.from_vector_store(self.vector_store)

    def ask(self, question: str, hybrid: bool = True) -> RAGResponse:
        if self.vector_store.count() == 0:
            raise RuntimeError(
                f"The index '{self.vector_store.collection.name}' is empty. Run "
                "`python scripts/seed_index.py --strategy fixed` first (and make sure "
                "CHUNKING_STRATEGY / CHROMA_COLLECTION in .env point at that collection).")

        # --- Retrieval ---
        dense_results = dense_retrieve(question, self.vector_store)
        if hybrid:
            sparse_results = sparse_retrieve(question, self.bm25_index)
            fused = reciprocal_rank_fusion(dense_results, sparse_results)
        else:
            fused = dense_results

        candidates = fused[: settings.TOP_K_RERANK_CANDIDATES]
        top_chunks = rerank(question, candidates, method=self.rerank_method)

        # --- Confidence gate: refuse rather than hallucinate ---
        r_conf = retrieval_confidence(top_chunks)
        if not top_chunks or r_conf < settings.MIN_RETRIEVAL_CONFIDENCE:
            fallback = build_fallback_response(question, top_chunks)
            return RAGResponse(
                question=question,
                answer=fallback["answer"],
                retrieved_chunks=top_chunks,
                is_fallback=True,
                fallback_payload=fallback,
            )

        # --- Generation ---
        answer = generate_answer(question, top_chunks)

        # --- Citation verification ---
        verified_claims = verify_all_citations(answer, top_chunks) if self.verify_citations else []

        # --- Confidence scoring ---
        confidence = score_answer(question, answer, top_chunks, verified_claims)

        return RAGResponse(
            question=question,
            answer=answer,
            retrieved_chunks=top_chunks,
            verified_claims=verified_claims,
            confidence=confidence,
        )
