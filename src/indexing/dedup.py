"""
Phase 1.4 — Near-duplicate detection before insertion.

Before inserting a chunk, check cosine similarity against existing chunk
embeddings. Flag and skip anything above the similarity threshold so the
retriever never wastes context-window slots on redundant content.
"""
from typing import List, Tuple

import numpy as np

from src.config import settings


def cosine_similarity_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_norm = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)
    b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-8)
    return a_norm @ b_norm.T


def filter_duplicates(
    new_embeddings: List[List[float]],
    existing_embeddings: List[List[float]],
    threshold: float = None,
) -> Tuple[List[int], List[int]]:
    """
    Returns (keep_indices, duplicate_indices) into new_embeddings.
    A new chunk is a duplicate if its cosine similarity to ANY existing
    chunk (or any earlier chunk in this same batch) exceeds the threshold.
    """
    threshold = threshold if threshold is not None else settings.DEDUP_SIMILARITY_THRESHOLD
    if not new_embeddings:
        return [], []

    new_arr = np.array(new_embeddings)
    keep_indices, duplicate_indices = [], []
    accepted = np.array(existing_embeddings) if existing_embeddings else np.empty((0, new_arr.shape[1]))

    for i in range(len(new_arr)):
        candidate = new_arr[i : i + 1]
        if accepted.shape[0] > 0:
            sims = cosine_similarity_matrix(candidate, accepted)
            if sims.max() > threshold:
                duplicate_indices.append(i)
                continue
        keep_indices.append(i)
        accepted = np.vstack([accepted, candidate]) if accepted.shape[0] > 0 else candidate

    return keep_indices, duplicate_indices
