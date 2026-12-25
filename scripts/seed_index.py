"""
Seed script — indexes the sample documentation corpus so reviewers can
spin up the project and test it immediately.

Usage:
    python scripts/seed_index.py --strategy fixed
    python scripts/seed_index.py --strategy structure
    python scripts/seed_index.py --strategy semantic
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import settings
from src.indexing.bm25_index import BM25Index
from src.indexing.dedup import filter_duplicates
from src.indexing.embeddings import embed_texts
from src.indexing.vector_store import VectorStore
from src.ingestion.pipeline import run_ingestion


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", default="fixed", choices=["fixed", "structure", "semantic"])
    parser.add_argument("--raw-dir", default=settings.RAW_DIR)
    parser.add_argument("--processed-dir", default=settings.PROCESSED_DIR)
    parser.add_argument("--collection", default=None,
                         help="Chroma collection name; defaults to rag_chunks_<strategy> "
                              "so different strategies don't overwrite each other.")
    parser.add_argument("--reset", action="store_true",
                         help="Wipe the collection first (use after editing/removing documents).")
    args = parser.parse_args()

    if not settings.OPENAI_API_KEY:
        sys.exit("OPENAI_API_KEY is not set. Copy .env.example to .env and add your key "
                 "(embeddings always use OpenAI).")

    embed_fn = (lambda texts: embed_texts(texts)) if args.strategy == "semantic" else None
    chunks = run_ingestion(args.raw_dir, args.processed_dir, strategy=args.strategy, embed_fn=embed_fn)

    if not chunks:
        print("No documents found in", args.raw_dir)
        return

    collection = args.collection or f"rag_chunks_{args.strategy}"
    vs = VectorStore(collection_name=collection)
    if args.reset:
        vs.reset()
        print(f"Collection '{collection}' reset.")
    if collection != settings.CHROMA_COLLECTION:
        print(f"NOTE: the app reads collection '{settings.CHROMA_COLLECTION}'. To query this one, "
              f"set CHUNKING_STRATEGY={args.strategy} (or CHROMA_COLLECTION={collection}) in .env")

    print("Embedding chunks...")
    new_embeddings = embed_texts([c.text for c in chunks])

    existing_embeddings = vs.all_embeddings() if vs.count() else []
    keep_idx, dup_idx = filter_duplicates(new_embeddings, existing_embeddings)
    print(f"Keeping {len(keep_idx)} chunks, skipping {len(dup_idx)} near-duplicates")

    kept_chunks = [chunks[i] for i in keep_idx]
    if not kept_chunks and vs.count():
        print("Nothing new to add (already indexed). Use --reset to rebuild from scratch.")
    kept_embeddings = [new_embeddings[i] for i in keep_idx]
    vs.add_chunks(kept_chunks, embeddings=kept_embeddings)

    bm25 = BM25Index.from_vector_store(vs)
    bm25.save(str(Path(args.processed_dir) / f"bm25_{args.strategy}.pkl"))

    print(f"Done. Collection '{collection}' now has {vs.count()} chunks.")


if __name__ == "__main__":
    main()
