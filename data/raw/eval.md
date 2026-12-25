# Evaluation Framework

## Golden Dataset
The evaluation framework relies on a hand-written golden Q&A dataset of
50+ question-answer pairs tied to specific sections of the document
corpus. The dataset includes straightforward lookups, multi-hop questions
that require combining information from two documents, questions with no
answer in the corpus, and ambiguous questions.

## Metrics
Four metrics are computed for every test case: answer correctness
(judged by an LLM against the golden answer), faithfulness (are all
claims grounded in retrieved context?), retrieval relevance (were the
right chunks retrieved?), and citation accuracy (do citations actually
support the claims they're attached to?).

## Chunking Strategy Comparison
The same eval suite is run across all three chunking strategies — fixed,
structure-aware, and semantic — to produce a comparison report showing
which strategy performs best on which metric. This comparison data
directly informs which chunking strategy is used in production.
