"""Small statistics helpers for comparing retrieval systems honestly."""
from __future__ import annotations

import numpy as np


def rank_of(S: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Rank of the correct video for every query (1 = first). S: [n_queries, n_videos]."""
    return 1 + (S > S[np.arange(len(gt)), gt][:, None]).sum(axis=1)


def paired_bootstrap_ci(a, b, n_boot: int = 2000, seed: int = 0):
    """Compare two systems scored on the SAME queries.

    a, b: one number per query for each system (e.g. 1 if the right video was first, else 0).
    Returns (mean(b - a), lo, hi): the average difference and a 95% bootstrap interval,
    found by re-drawing the queries with replacement many times.
    """
    d = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))