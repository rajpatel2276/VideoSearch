"""Learned fusion of frame-level and crop-level evidence into one score per (query, video)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FEATURES = ["f_max", "f_mean", "f_top3", "c_obj", "c_person", "has_obj", "has_person", "log_n_crops"]


def build_features(Q, F, frame_video, E, crop_video, crop_cls):
    """One feature vector for every (query, video) pair.

    Q [n_queries, d] text vectors; F [n_frames, d] frame vectors (frames of a video must be
    contiguous); E [n_crops, d] crop vectors with their video and class.
    Returns (X [n_queries, n_videos, len(FEATURES)], video_names, raw) where `raw` keeps the
    unfilled scores (-1 = video has no such crop) for the hand-written baselines.
    """
    names, starts = [], []
    for i, v in enumerate(frame_video):
        if not names or names[-1] != v:
            names.append(v)
            starts.append(i)
    assert len(set(names)) == len(names), "frames of a video are not contiguous"
    bounds = starts + [len(frame_video)]
    col = {n: i for i, n in enumerate(names)}
    nq, nv = Q.shape[0], len(names)

    # --- frame evidence: three ways of pooling a video's frame scores
    sims = Q @ F.T
    f_max = np.maximum.reduceat(sims, starts, axis=1)
    f_mean = np.add.reduceat(sims, starts, axis=1) / np.diff(bounds)
    f_top3 = np.stack([np.sort(sims[:, s:e], axis=1)[:, -3:].mean(axis=1)
                       for s, e in zip(bounds[:-1], bounds[1:])], axis=1)

    # --- crop evidence: best person crop and best other-object crop per video
    csims = Q @ E.T
    c_obj = np.full((nq, nv), -1.0, dtype=sims.dtype)
    c_per = np.full((nq, nv), -1.0, dtype=sims.dtype)
    has_obj, has_per, n_crops = np.zeros(nv), np.zeros(nv), np.zeros(nv)
    groups: dict[tuple[int, bool], list[int]] = {}
    for j, (v, c) in enumerate(zip(crop_video, crop_cls)):
        if v in col:
            n_crops[col[v]] += 1
            groups.setdefault((col[v], c == "person"), []).append(j)
    for (vi, is_person), js in groups.items():
        best = csims[:, js].max(axis=1)
        if is_person:
            c_per[:, vi], has_per[vi] = best, 1.0
        else:
            c_obj[:, vi], has_obj[vi] = best, 1.0

    def bcast(v):  # per-video value -> same value for every query
        return np.broadcast_to(v[None, :], (nq, nv))

    X = np.stack([
        f_max, f_mean, f_top3,
        np.where(bcast(has_obj) > 0, c_obj, 0.0),   # missing crops are filled with 0 ...
        np.where(bcast(has_per) > 0, c_per, 0.0),
        bcast(has_obj), bcast(has_per),             # ... and flagged, so the model can tell
        bcast(np.log1p(n_crops)),
    ], axis=-1).astype(np.float32)
    raw = {"f_top3": f_top3, "c_obj": c_obj, "c_person": c_per}
    return X, names, raw


def _loss_and_grad(X, gt, w, l2):
    """Softmax cross-entropy over all videos: the correct video should score highest."""
    logits = X @ w
    logits = logits - logits.max(axis=1, keepdims=True)
    p = np.exp(logits)
    p /= p.sum(axis=1, keepdims=True)
    rows = np.arange(len(gt))
    loss = -np.log(p[rows, gt] + 1e-12).mean() + l2 * float(w @ w)
    p[rows, gt] -= 1.0                                  # (probability - one-hot answer)
    grad = np.einsum("qv,qvf->f", p, X) / len(gt) + 2 * l2 * w
    return loss, grad


@dataclass
class LinearFusion:
    w: np.ndarray       # one weight per (standardised) feature
    mu: np.ndarray
    sd: np.ndarray
    final_loss: float

    def score(self, X: np.ndarray) -> np.ndarray:
        """X [n_queries, n_videos, n_features] -> scores [n_queries, n_videos]."""
        return ((X - self.mu) / self.sd) @ self.w


def fit_fusion(X, gt, l2: float = 1e-3, lr: float = 0.05, steps: int = 400) -> LinearFusion:
    """Fit a linear scorer with the Adam optimiser (full batch)."""
    nf = X.shape[2]
    flat = X.reshape(-1, nf)
    mu, sd = flat.mean(axis=0), flat.std(axis=0) + 1e-8
    Z = ((X - mu) / sd).astype(np.float32)
    w = np.zeros(nf, dtype=np.float32)
    m, v = np.zeros_like(w), np.zeros_like(w)
    b1, b2, eps = 0.9, 0.999, 1e-8
    loss = float("nan")
    for t in range(1, steps + 1):
        loss, g = _loss_and_grad(Z, gt, w, l2)
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        w = w - lr * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)
    return LinearFusion(w=w, mu=mu, sd=sd, final_loss=float(loss))