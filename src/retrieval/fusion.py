"""
Phase 2.3 — Reciprocal Rank Fusion (RRF).

Combines dense and sparse ranked lists into a single ranked list. RRF
assigns scores based on rank position (not raw score, which avoids the
apples-to-oranges problem of cosine similarity vs BM25 score scales),
weighted so you can tune dense vs sparse contribution per use case.
"""
from typing import List

from src.config import settings


def reciprocal_rank_fusion(
    dense_results: List[dict],
    sparse_results: List[dict],
    dense_weight: float = None,
    sparse_weight: float = None,
    k: int = 60,
) -> List[dict]:
    """
    Standard RRF: score(doc) = weight * 1 / (k + rank)
    k=60 is the commonly-used constant from the original RRF paper — it
    dampens the impact of very high individual ranks.
    """
    dense_weight = dense_weight if dense_weight is not None else settings.DENSE_WEIGHT
    sparse_weight = sparse_weight if sparse_weight is not None else settings.SPARSE_WEIGHT

    scores: dict = {}
    chunk_lookup: dict = {}

    for rank, item in enumerate(dense_results):
        cid = item["chunk_id"]
        scores[cid] = scores.get(cid, 0.0) + dense_weight * (1.0 / (k + rank + 1))
        chunk_lookup[cid] = dict(item, dense_score=item.get("score", 0.0), source_kind="dense")

    for rank, item in enumerate(sparse_results):
        cid = item["chunk_id"]
        scores[cid] = scores.get(cid, 0.0) + sparse_weight * (1.0 / (k + rank + 1))
        chunk_lookup.setdefault(cid, dict(item, source_kind="sparse"))

    ranked_ids = sorted(scores.keys(), key=lambda cid: scores[cid], reverse=True)
    fused = []
    for cid in ranked_ids:
        entry = dict(chunk_lookup[cid])
        entry["fusion_score"] = scores[cid]
        fused.append(entry)
    return fused
