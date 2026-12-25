"""
Phase 4.2 / 4.3 — Run the full eval suite, and compare chunking strategies.

Usage:
    python -m src.eval.run_eval --golden data/golden_qa.json
"""
import argparse
import json
import statistics
from typing import List

from src.eval.golden_dataset import SAMPLE_GOLDEN_SET, load_golden_set
from src.eval.metrics import EvalResult, evaluate_single
from src.rag_pipeline import RAGPipeline


def run_eval_suite(golden_qas, pipeline: RAGPipeline) -> List[EvalResult]:
    results = []
    for golden in golden_qas:
        response = pipeline.ask(golden.question)
        result = evaluate_single(golden, response)
        results.append(result)
        print(f"[{result.question_type:10s}] correctness={result.answer_correctness:.2f} "
              f"faithfulness={result.faithfulness:.2f} "
              f"retrieval={result.retrieval_relevance:.2f} "
              f"citation={result.citation_accuracy:.2f}  | {golden.question[:60]}")
    return results


def summarize(results: List[EvalResult]) -> dict:
    def avg(attr):
        vals = [getattr(r, attr) for r in results]
        return round(statistics.mean(vals), 4) if vals else 0.0

    return {
        "n_questions": len(results),
        "avg_answer_correctness": avg("answer_correctness"),
        "avg_faithfulness": avg("faithfulness"),
        "avg_retrieval_relevance": avg("retrieval_relevance"),
        "avg_citation_accuracy": avg("citation_accuracy"),
    }


def compare_chunking_strategies(golden_qas, strategies=("fixed", "structure", "semantic")):
    """
    Phase 4.3 — Re-index with each chunking strategy and run the eval suite
    against each, producing a comparison report. NOTE: requires you to have
    already run ingestion separately per strategy (see scripts/seed_index.py
    --strategy <name>), since re-indexing here would require raw docs again.
    """
    from src.indexing.vector_store import VectorStore
    from src.indexing.bm25_index import BM25Index

    report = {}
    for strategy in strategies:
        collection_name = f"rag_chunks_{strategy}"
        try:
            vs = VectorStore(collection_name=collection_name)
            if vs.count() == 0:
                print(f"[compare] skipping '{strategy}' — collection is empty. "
                      f"Run seed_index.py --strategy {strategy} first.")
                continue
            bm25 = BM25Index.from_vector_store(vs)
            pipeline = RAGPipeline(vector_store=vs, bm25_index=bm25)
            results = run_eval_suite(golden_qas, pipeline)
            report[strategy] = summarize(results)
        except Exception as e:
            print(f"[compare] error evaluating '{strategy}': {e}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--golden", default=None, help="Path to golden_qa.json (uses sample set if omitted)")
    parser.add_argument("--compare-strategies", action="store_true",
                         help="Run comparison across fixed/structure/semantic chunking")
    args = parser.parse_args()

    golden_qas = load_golden_set(args.golden) if args.golden else SAMPLE_GOLDEN_SET

    if args.compare_strategies:
        report = compare_chunking_strategies(golden_qas)
        print("\n=== Chunking Strategy Comparison ===")
        print(json.dumps(report, indent=2))
    else:
        pipeline = RAGPipeline()
        results = run_eval_suite(golden_qas, pipeline)
        summary = summarize(results)
        print("\n=== Eval Summary ===")
        print(json.dumps(summary, indent=2))
