# Tech Stack

## Language
Python 3.11+, chosen because it is the ecosystem standard for AI tooling.

## Embeddings
text-embedding-3-small from OpenAI. Chosen for being cost-effective while
maintaining high retrieval quality.

## Vector Store
ChromaDB, used in file-based/persistent mode for simplicity, though
Qdrant is a supported alternative for containerized deployments.

## Sparse Search
BM25 via the rank_bm25 library, used for exact keyword matching that
complements semantic search.

## LLM
GPT-4o or Claude Sonnet, chosen for strong grounding behavior and
reliable citation formatting.

## API
FastAPI, chosen for its async-native design suited to production
workloads.
