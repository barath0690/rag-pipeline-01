# Hybrid RAG Pipeline over Internal Docs

A production-grade Retrieval-Augmented Generation system: hybrid dense +
sparse retrieval, three configurable chunking strategies, cross-encoder
reranking, grounded generation with verified citations, confidence
scoring, and an automated eval framework.

## Architecture

```
Documents → Ingestion/Chunking → Dual Indexing (Dense + Sparse)
                                          │
User Question → Hybrid Retrieval (RRF fusion) → Reranking
                                          │
                    Confidence Gate → Generation (LLM + citations)
                                          │
                    Citation Verification → Confidence Scoring → Answer
```

| Phase | What it does | Code |
|---|---|---|
| 1. Ingestion | Load md/txt/html/pdf, chunk 3 ways, embed, dedup | `src/ingestion/`, `src/indexing/` |
| 2. Retrieval | Dense (Chroma) + sparse (BM25) → RRF fusion → rerank | `src/retrieval/` |
| 3. Generation | Grounded prompt, citation verification, confidence scoring | `src/generation/` |
| 4. Eval | Golden Q&A set, 4 automated metrics, chunking comparison | `src/eval/` |
| 5. API/UI | FastAPI service, Streamlit dashboard | `src/api/`, `dashboard/` |

## Quickstart (VS Code)

1. `File > Open Folder...` -> the `rag-pipeline` folder (the one containing `src/`).
2. Terminal > New Terminal, then:
   ```bash
   python -m venv venv
   venv\Scripts\activate          # Windows   (macOS/Linux: source venv/bin/activate)
   pip install -r requirements.txt
   copy .env.example .env          # macOS/Linux: cp .env.example .env  -> then put your OPENAI_API_KEY in .env
   ```
3. `Ctrl+Shift+P` > "Python: Select Interpreter" > pick the `venv` one.
4. Open **Run and Debug** (Ctrl+Shift+D) and run, in order: **1) Seed index**, then **2) Ask a question**,
   **3) API** or **4) Dashboard**. Or use the terminal commands below.

## Quickstart

### 1. Install dependencies

```bash
python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure API keys

```bash
cp .env.example .env
# edit .env and set OPENAI_API_KEY (and/or ANTHROPIC_API_KEY)
```

### 3. Seed the index with the sample corpus

A sample documentation corpus is already in `data/raw/` — 4 markdown
files describing this project's own architecture (handy for testing
retrieval since you can sanity-check answers against the source).

```bash
python scripts/seed_index.py --strategy fixed
```

### 4. Ask a question

```bash
python scripts/ask.py "How does the system combine dense and sparse retrieval?"
```

### 5. Run the API

```bash
uvicorn src.api.main:app --reload
# then POST to http://localhost:8000/v1/ask with {"question": "..."}
# interactive docs at http://localhost:8000/docs
```

### 6. Run the dashboard

```bash
streamlit run dashboard/app.py
```

### 7. Run everything with Docker

```bash
docker compose up --build
# API:       http://localhost:8000
# Dashboard: http://localhost:8501
```

## Running the eval suite

```bash
# Run against the sample golden set (data/golden_qa.json)
python -m src.eval.run_eval --golden data/golden_qa.json

# Compare chunking strategies (index with each strategy first)
python scripts/seed_index.py --strategy fixed
python scripts/seed_index.py --strategy structure
python scripts/seed_index.py --strategy semantic
python -m src.eval.run_eval --compare-strategies
```

**Before relying on this for real evaluation**, expand `data/golden_qa.json`
to 50+ hand-written question/answer pairs covering: straightforward
lookups, multi-hop questions, no-answer questions, and ambiguous
questions. The sample set has 5 entries as a template — see
`src/eval/golden_dataset.py`.

## Running tests

```bash
pytest tests/ -v
```

The smoke tests (`tests/test_smoke.py`) cover loaders, chunkers, RRF
fusion math, citation parsing, and dedup logic — none require API keys,
so they're safe to run in CI. Anything touching embeddings/generation/
LLM-judges needs a live `OPENAI_API_KEY`.

## Key configuration (`.env`)

| Variable | Purpose | Default |
|---|---|---|
| `DENSE_WEIGHT` / `SPARSE_WEIGHT` | RRF fusion weighting | 0.7 / 0.3 |
| `TOP_K_DENSE` / `TOP_K_SPARSE` | Candidates per retrieval path | 10 / 10 |
| `TOP_K_RERANK_CANDIDATES` | Candidates sent to reranker | 20 |
| `TOP_K_FINAL` | Chunks kept for generation | 5 |
| `DEDUP_SIMILARITY_THRESHOLD` | Cosine sim above which chunks are dropped as dupes | 0.95 |
| `MIN_RETRIEVAL_CONFIDENCE` | Below this, refuse to answer instead of hallucinating | 0.35 |

## Design notes / talking points

- **Why RRF over raw score blending**: cosine similarity and BM25 scores
  live on incompatible scales. RRF uses rank position instead, which is
  scale-invariant and much harder to get subtly wrong.
- **Why a confidence gate before generation**: cheaper and safer to admit
  "I don't have enough context" than to generate a fluent, wrong answer
  and hope citation verification catches it after the fact.
- **Why verify citations post-hoc rather than trust the model**: LLMs
  reliably produce well-formatted citations that don't always support the
  attached claim. A second LLM-as-judge pass, scoped to one claim/citation
  pair at a time, catches this far more reliably than asking the
  generation call to "be careful."
- **Why three chunking strategies**: there's no universally-best chunking
  approach — structure-aware chunking wins on docs with clean headers,
  semantic chunking wins on prose-heavy docs without clear structure, and
  fixed-size is the cheap baseline to beat. The eval framework's chunking
  comparison (`--compare-strategies`) is what should actually decide
  which one ships to production, not intuition.

## Extending this project

- Swap Chroma for Qdrant by replacing `src/indexing/vector_store.py`
  (interface is intentionally narrow: `add_chunks`, `query`, `all_chunks_raw`).
- Swap the reranker backend: `src/retrieval/reranker.py` supports
  `cross_encoder` (local, free) and `llm` (LLM-as-judge, costs a call).
- The pipeline is stateless per question by design (Phase 3 of the spec).
  Adding conversational follow-ups would mean threading chat history into
  `src/generation/prompt.py`'s message builder.
