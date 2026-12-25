"""
Phase 1 orchestrator — runs load -> chunk -> (index happens in indexing/).
Also persists raw + processed docs to disk so you can re-index without
re-uploading source files.
"""
import json
import os
from typing import List

from src.ingestion.chunkers import Chunk, chunk_fixed_size, chunk_structure_aware, chunk_semantic
from src.ingestion.loaders import LoadedDocument, load_directory


def run_ingestion(raw_dir: str, processed_dir: str, strategy: str = "fixed",
                   embed_fn=None) -> List[Chunk]:
    """
    Load every supported document in raw_dir, chunk it with the requested
    strategy, and persist both the raw docs and the resulting chunks under
    processed_dir/<strategy>.json.
    """
    os.makedirs(processed_dir, exist_ok=True)
    docs = load_directory(raw_dir)

    all_chunks: List[Chunk] = []
    for doc in docs:
        if strategy == "fixed":
            chunks = chunk_fixed_size(doc)
        elif strategy == "structure":
            chunks = chunk_structure_aware(doc)
        elif strategy == "semantic":
            if embed_fn is None:
                raise ValueError("semantic chunking requires an embed_fn")
            chunks = chunk_semantic(doc, embed_fn)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
        all_chunks.extend(chunks)

    out_path = os.path.join(processed_dir, f"chunks_{strategy}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump([c.__dict__ for c in all_chunks], f, indent=2)

    print(f"[ingestion] {len(docs)} docs -> {len(all_chunks)} chunks ({strategy}) -> {out_path}")
    return all_chunks
