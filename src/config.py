"""
Central configuration loaded from environment variables.
All modules import settings from here rather than reading os.environ directly.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

# Project root = folder containing src/. Paths are resolved against it so the
# app works no matter which directory VS Code / the terminal is started from.
ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")


def _path(value: str) -> str:
    p = Path(value)
    return str(p if p.is_absolute() else (ROOT_DIR / p).resolve())


_DEFAULT_MODELS = {"openai": "gpt-4o", "anthropic": "claude-sonnet-5-5"}


def _is_openrouter_key(key: str) -> bool:
    return key.startswith("sk-or-")


class Settings:
    ROOT_DIR = str(ROOT_DIR)

    # API keys
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")

    # OpenAI-compatible endpoint. Auto-set to OpenRouter when the key starts with "sk-or-".
    OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL") or (
        "https://openrouter.ai/api/v1" if _is_openrouter_key(OPENAI_API_KEY) else None)
    USING_OPENROUTER = bool(OPENAI_BASE_URL and "openrouter" in OPENAI_BASE_URL)

    # Model selection
    LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai").strip().lower()
    # Falls back to a sensible model for the chosen provider (previously a
    # "gpt-4o" default was sent to Anthropic when LLM_PROVIDER=anthropic).
    GENERATION_MODEL = os.getenv("GENERATION_MODEL") or _DEFAULT_MODELS.get(LLM_PROVIDER, "gpt-4o")
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    if USING_OPENROUTER:  # OpenRouter model ids are "vendor/model"
        if "/" not in GENERATION_MODEL and LLM_PROVIDER == "openai":
            GENERATION_MODEL = f"openai/{GENERATION_MODEL}"
        if "/" not in EMBEDDING_MODEL:
            EMBEDDING_MODEL = f"openai/{EMBEDDING_MODEL}"

    # Retrieval tuning
    DENSE_WEIGHT = float(os.getenv("DENSE_WEIGHT", "0.7"))
    SPARSE_WEIGHT = float(os.getenv("SPARSE_WEIGHT", "0.3"))
    TOP_K_DENSE = int(os.getenv("TOP_K_DENSE", "10"))
    TOP_K_SPARSE = int(os.getenv("TOP_K_SPARSE", "10"))
    TOP_K_RERANK_CANDIDATES = int(os.getenv("TOP_K_RERANK_CANDIDATES", "20"))
    TOP_K_FINAL = int(os.getenv("TOP_K_FINAL", "5"))

    # Storage
    CHROMA_PERSIST_DIR = _path(os.getenv("CHROMA_PERSIST_DIR", "./data/chroma"))
    PROCESSED_DIR = _path(os.getenv("PROCESSED_DIR", "./data/processed"))
    RAW_DIR = _path(os.getenv("RAW_DIR", "./data/raw"))
    # seed_index.py writes to "rag_chunks_<strategy>". The app MUST read from the
    # same collection (before, seed wrote "rag_chunks_fixed" but the app read
    # "rag_chunks" -> always an empty index).
    CHUNKING_STRATEGY = os.getenv("CHUNKING_STRATEGY", "fixed")
    CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION") or f"rag_chunks_{CHUNKING_STRATEGY}"
    DEDUP_SIMILARITY_THRESHOLD = float(os.getenv("DEDUP_SIMILARITY_THRESHOLD", "0.95"))

    # Retrieval confidence threshold below which we refuse to answer
    MIN_RETRIEVAL_CONFIDENCE = float(os.getenv("MIN_RETRIEVAL_CONFIDENCE", "0.35"))


settings = Settings()
