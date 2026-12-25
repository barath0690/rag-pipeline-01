# System Architecture

## Overview
This RAG pipeline ingests internal documentation, indexes it with hybrid
search, retrieves relevant context for a question, and generates grounded
answers with inline citations.

## Hybrid Retrieval
The system runs two retrieval paths in parallel: dense retrieval over a
vector store using text-embedding-3-small, and sparse retrieval using
BM25 keyword matching. Results from both paths are combined using
Reciprocal Rank Fusion (RRF), with configurable weighting such as
0.7 dense / 0.3 sparse. This catches both semantic matches and exact
keyword matches like function names or config keys.

## Reranking
After fusion, the top 20 candidates are sent through a cross-encoder
reranker or an LLM-as-judge, which scores each chunk's relevance to the
actual question. Only the top 5 chunks are kept for generation. This
second pass improves precision significantly over fusion alone.

## Confidence Gating
If retrieval confidence falls below a threshold, the system does not
attempt to generate an answer. Instead it returns a structured response
describing what it found, what it couldn't find, and which documents
might be worth checking manually. This avoids hallucination in low-signal
cases.
