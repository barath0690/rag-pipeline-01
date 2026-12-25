from typing import List, Optional

from pydantic import BaseModel


class AskRequest(BaseModel):
    question: str
    hybrid: bool = True


class ChunkOut(BaseModel):
    chunk_id: str
    text: str
    source: Optional[str] = None
    section_heading: Optional[str] = None
    score: Optional[float] = None
    rerank_score: Optional[float] = None


class ConfidenceOut(BaseModel):
    retrieval_confidence: float
    citation_coverage: float
    completeness: float
    composite_score: float


class AskResponse(BaseModel):
    question: str
    answer: str
    retrieved_chunks: List[ChunkOut]
    confidence: Optional[ConfidenceOut] = None
    is_fallback: bool = False


class DocumentInfo(BaseModel):
    source: str
    chunk_count: int
    chunking_strategies: List[str]


class IngestResponse(BaseModel):
    documents_loaded: int
    chunks_created: int
    duplicates_skipped: int
