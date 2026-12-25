"""
Phase 5.1 — FastAPI service.

  POST /v1/ask        — question in, answer + citations + confidence out
  GET  /v1/documents   — list indexed documents
  POST /v1/ingest      — index new documents from data/raw

Run with: uvicorn src.api.main:app --reload
"""
import os
from collections import defaultdict

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from src.api.schemas import (
    AskRequest, AskResponse, ChunkOut, ConfidenceOut,
    DocumentInfo, IngestResponse,
)
from src.indexing.dedup import filter_duplicates
from src.indexing.embeddings import embed_texts
from src.indexing.vector_store import VectorStore
from src.config import settings
from src.ingestion.pipeline import run_ingestion
from src.rag_pipeline import RAGPipeline

app = FastAPI(
    title="RAG Pipeline API",
    description="Hybrid search RAG system with citation verification and confidence scoring.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_pipeline: RAGPipeline = None


def get_pipeline() -> RAGPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = RAGPipeline()
    return _pipeline


@app.post("/v1/ask", response_model=AskResponse)
def ask(request: AskRequest):
    pipeline = get_pipeline()
    try:
        response = pipeline.ask(request.question, hybrid=request.hybrid)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    chunks_out = [
        ChunkOut(
            chunk_id=c["chunk_id"],
            text=c["text"],
            source=c.get("metadata", {}).get("source"),
            section_heading=c.get("metadata", {}).get("section_heading"),
            score=c.get("score"),
            rerank_score=c.get("rerank_score"),
        )
        for c in response.retrieved_chunks
    ]

    confidence_out = None
    if response.confidence is not None:
        confidence_out = ConfidenceOut(
            retrieval_confidence=response.confidence.retrieval_confidence,
            citation_coverage=response.confidence.citation_coverage,
            completeness=response.confidence.completeness,
            composite_score=response.confidence.composite_score,
        )

    return AskResponse(
        question=response.question,
        answer=response.answer,
        retrieved_chunks=chunks_out,
        confidence=confidence_out,
        is_fallback=response.is_fallback,
    )


@app.get("/v1/documents", response_model=list[DocumentInfo])
def list_documents():
    pipeline = get_pipeline()
    raw = pipeline.vector_store.all_chunks_raw()
    by_source = defaultdict(lambda: {"count": 0, "strategies": set()})
    for meta in raw["metadatas"]:
        source = meta.get("source", "unknown")
        by_source[source]["count"] += 1
        by_source[source]["strategies"].add(meta.get("chunking_strategy", "unknown"))
    return [
        DocumentInfo(source=src, chunk_count=info["count"], chunking_strategies=list(info["strategies"]))
        for src, info in by_source.items()
    ]


@app.post("/v1/ingest", response_model=IngestResponse)
def ingest(strategy: str = "fixed", raw_dir: str = settings.RAW_DIR, processed_dir: str = settings.PROCESSED_DIR):
    pipeline = get_pipeline()
    if strategy not in ("fixed", "structure", "semantic"):
        raise HTTPException(status_code=400, detail=f"Unknown strategy: {strategy}")

    embed_fn = (lambda texts: embed_texts(texts)) if strategy == "semantic" else None
    chunks = run_ingestion(raw_dir, processed_dir, strategy=strategy, embed_fn=embed_fn)

    if not chunks:
        return IngestResponse(documents_loaded=0, chunks_created=0, duplicates_skipped=0)

    new_embeddings = embed_texts([c.text for c in chunks])
    store = pipeline.vector_store
    existing_embeddings = store.all_embeddings() if store.count() else []

    keep_idx, dup_idx = filter_duplicates(new_embeddings, existing_embeddings)
    kept_chunks = [chunks[i] for i in keep_idx]
    kept_embeddings = [new_embeddings[i] for i in keep_idx]

    pipeline.vector_store.add_chunks(kept_chunks, embeddings=kept_embeddings)
    pipeline.refresh_bm25()

    sources = {c.source for c in chunks}
    return IngestResponse(
        documents_loaded=len(sources),
        chunks_created=len(kept_chunks),
        duplicates_skipped=len(dup_idx),
    )


@app.get("/health")
def health():
    return {"status": "ok"}
