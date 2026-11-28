"""Retrieval metrics shared by every evaluation script."""
from __future__ import annotations

from typing import Optional, Sequence


def first_correct_rank(ranked: Sequence[str], relevant: Sequence[str]) -> Optional[int]:
    """1-based rank of the first relevant item in `ranked`, or None if none appears."""
    rel = set(relevant)
    for i, item in enumerate(ranked, start=1):
        if item in rel:
            return i
    return None


def recall_at_k(ranks: Sequence[Optional[int]], k: int) -> float:
    """Fraction of queries whose first correct result is within the top k."""
    return sum(r is not None and r <= k for r in ranks) / len(ranks)


def mean_reciprocal_rank(ranks: Sequence[Optional[int]]) -> float:
    """Average of 1/rank; a query with no correct result in the list scores 0."""
    return sum(1.0 / r if r else 0.0 for r in ranks) / len(ranks)