"""
Phase 1.3 — Embedding generation via OpenAI text-embedding-3-small.
"""
from typing import List

from openai import OpenAI

from src.config import settings

_client = None


def get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(api_key=settings.OPENAI_API_KEY, base_url=settings.OPENAI_BASE_URL)
    return _client


def embed_texts(texts: List[str], model: str = None) -> List[List[float]]:
    """Embed a batch of texts. OpenAI allows up to ~2048 inputs per call,
    but we chunk into batches of 100 to stay well within request-size limits."""
    model = model or settings.EMBEDDING_MODEL
    client = get_client()
    all_embeddings = []
    batch_size = 100
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        resp = client.embeddings.create(model=model, input=batch)
        all_embeddings.extend([d.embedding for d in resp.data])
    return all_embeddings


def embed_query(query: str, model: str = None) -> List[float]:
    return embed_texts([query], model=model)[0]
