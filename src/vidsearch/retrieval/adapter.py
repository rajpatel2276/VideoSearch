"""A small trainable layer on top of frozen SigLIP text vectors (the query-side adapter)."""
from __future__ import annotations

import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class TextAdapter(nn.Module):
    """q -> normalize(q + MLP(q)).

    The last layer starts at zero, so an untrained adapter returns its input unchanged:
    it begins exactly at the zero-shot baseline and training can only move away from it.
    """

    def __init__(self, dim: int = 768, hidden: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, dim))
        nn.init.zeros_(self.net[3].weight)
        nn.init.zeros_(self.net[3].bias)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(20.0)))  # learned "temperature"

    def forward(self, q: torch.Tensor) -> torch.Tensor:
        return F.normalize(q + self.net(q), dim=-1)

    @torch.no_grad()
    def adapt(self, q: np.ndarray) -> np.ndarray:
        """numpy in, numpy out, in eval mode (no dropout)."""
        was_training = self.training
        self.eval()
        dev = next(self.parameters()).device
        out = self(torch.from_numpy(np.ascontiguousarray(q, dtype=np.float32)).to(dev)).cpu().numpy()
        self.train(was_training)
        return out


def info_nce(text_vecs: torch.Tensor, video_vecs: torch.Tensor, logit_scale: torch.Tensor):
    """Symmetric InfoNCE: in a batch, caption i must pick video i out of all the videos,
    and video i must pick caption i out of all the captions."""
    scale = logit_scale.exp().clamp(max=100.0)
    logits = scale * text_vecs @ video_vecs.T
    target = torch.arange(len(logits), device=logits.device)
    return (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2


def build_caption_table(pair_video: np.ndarray, n_videos: int):
    """For every video, the rows of its captions. Returns (table [n_videos, max_count] padded
    with -1, counts [n_videos])."""
    counts = np.bincount(pair_video, minlength=n_videos)
    order = np.argsort(pair_video, kind="stable")
    sorted_vids = pair_video[order]
    first = np.concatenate([[0], np.cumsum(counts)[:-1]])
    pos = np.arange(len(order)) - first[sorted_vids]          # rank of each caption within its video
    table = np.full((n_videos, int(counts.max())), -1, dtype=np.int64)
    table[sorted_vids, pos] = order
    return table, counts


def sample_batch(rng, train_videos, frame_starts, frame_counts, cap_table, cap_counts,
                 batch: int, k_frames: int):
    """`batch` DISTINCT videos (so no two captions in a batch describe the same video and
    become false negatives); for each, one random caption and `k_frames` random frames."""
    vids = rng.choice(train_videos, size=batch, replace=False)
    cap = cap_table[vids, (rng.random(batch) * cap_counts[vids]).astype(np.int64)]
    fidx = frame_starts[vids][:, None] + \
        (rng.random((batch, k_frames)) * frame_counts[vids][:, None]).astype(np.int64)
    return vids, cap, fidx


def train_adapter(text, frames, frame_starts, frame_counts, cap_table, cap_counts, train_videos,
                  val_fn, steps=3000, batch=256, k_frames=4, lr=1e-3, weight_decay=0.01,
                  hidden=1024, dropout=0.1, eval_every=250, seed=0, device="cpu", log=print):
    """Train the adapter; keep the checkpoint that scores best on held-out validation videos.

    text [n_captions, d] and frames [n_frames, d]: float32 torch tensors on `device`.
    val_fn(adapter) -> float, higher is better. It is also called before any training, so the
    returned adapter is never worse on validation than the untrained (zero-shot) one.
    Returns (adapter, history) with history = [(step, mean_train_loss, val_score), ...].
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    adapter = TextAdapter(text.shape[1], hidden, dropout).to(device)
    opt = torch.optim.AdamW([
        {"params": [p for n, p in adapter.named_parameters() if n != "logit_scale"],
         "weight_decay": weight_decay},
        {"params": [adapter.logit_scale], "weight_decay": 0.0, "lr": lr * 10},
    ], lr=lr)

    best_score = val_fn(adapter)
    best_state = copy.deepcopy(adapter.state_dict())
    history = [(0, float("nan"), best_score)]
    log(f"step    0  val {best_score:.4f}   (untrained adapter = zero-shot)")
    running = []
    for step in range(1, steps + 1):
        adapter.train()
        _, cap, fidx = sample_batch(rng, train_videos, frame_starts, frame_counts,
                                    cap_table, cap_counts, batch, k_frames)
        t = text[torch.from_numpy(cap).to(device)]
        v = F.normalize(frames[torch.from_numpy(fidx).to(device)].mean(dim=1), dim=-1)
        loss = info_nce(adapter(t), v, adapter.logit_scale)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        running.append(loss.item())
        if step % eval_every == 0 or step == steps:
            score = val_fn(adapter)
            history.append((step, float(np.mean(running)), score))
            flag = ""
            if score > best_score:
                best_score, best_state, flag = score, copy.deepcopy(adapter.state_dict()), "  <- best"
            log(f"step {step:4d}  train loss {np.mean(running):.3f}  val {score:.4f}{flag}")
            running = []
    adapter.load_state_dict(best_state)
    adapter.eval()
    return adapter, history


def save_adapter(adapter: TextAdapter, path) -> None:
    net = adapter.net
    torch.save({"dim": net[0].in_features, "hidden": net[0].out_features, "dropout": net[2].p,
                "state": adapter.state_dict()}, path)


def load_adapter(path, device: str = "cpu") -> TextAdapter:
    ckpt = torch.load(path, map_location=device)
    adapter = TextAdapter(ckpt["dim"], ckpt["hidden"], ckpt["dropout"])
    adapter.load_state_dict(ckpt["state"])
    return adapter.to(device).eval()