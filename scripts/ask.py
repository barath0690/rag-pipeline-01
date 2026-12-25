"""
CLI convenience script.

Usage:
    python scripts/ask.py "What embedding model does this project use?"
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.rag_pipeline import RAGPipeline


def main():
    if len(sys.argv) < 2:
        print('Usage: python scripts/ask.py "your question here"')
        sys.exit(1)

    question = " ".join(sys.argv[1:])
    pipeline = RAGPipeline()
    response = pipeline.ask(question)

    print("\n=== Answer ===")
    print(response.answer)

    if response.confidence:
        print("\n=== Confidence ===")
        print(f"Retrieval:   {response.confidence.retrieval_confidence:.2f}")
        print(f"Citations:   {response.confidence.citation_coverage:.2f}")
        print(f"Completeness:{response.confidence.completeness:.2f}")
        print(f"Composite:   {response.confidence.composite_score:.2f}")

    print("\n=== Retrieved Chunks ===")
    for i, c in enumerate(response.retrieved_chunks, start=1):
        print(f"[{i}] {c.get('metadata', {}).get('source', 'unknown')}")


if __name__ == "__main__":
    main()
