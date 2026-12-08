"""Retrieval metrics: Recall@k, MRR, nDCG@k."""

from __future__ import annotations

import math
from collections.abc import Iterable


def recall_at_k(relevant_ids: set[str], ranked_ids: list[str], k: int) -> float:
    if not relevant_ids:
        return 0.0
    hit = sum(1 for rid in ranked_ids[:k] if rid in relevant_ids)
    return hit / len(relevant_ids)


def mrr(relevant_ids: set[str], ranked_ids: list[str]) -> float:
    for i, rid in enumerate(ranked_ids, start=1):
        if rid in relevant_ids:
            return 1.0 / i
    return 0.0


def dcg_at_k(relevances: list[float], k: int) -> float:
    total = 0.0
    for i, rel in enumerate(relevances[:k], start=1):
        total += (2**rel - 1) / math.log2(i + 1)
    return total


def ndcg_at_k(relevant_ids: set[str], ranked_ids: list[str], k: int) -> float:
    relevances = [1.0 if rid in relevant_ids else 0.0 for rid in ranked_ids[:k]]
    ideal = sorted(relevances, reverse=True)
    ideal_dcg = dcg_at_k(ideal, k)
    if ideal_dcg == 0:
        # If no relevant in top-k but gold exists, score 0; if no gold, 0.
        return 0.0
    return dcg_at_k(relevances, k) / ideal_dcg


def mean(values: Iterable[float]) -> float:
    vals = list(values)
    return sum(vals) / len(vals) if vals else 0.0
