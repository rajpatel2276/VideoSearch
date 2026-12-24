"""Evaluate text-to-video retrieval on the MSR-VTT 1k-A test split.

Run: python scripts/eval_msrvtt.py [--name msrvtt]
"""
import argparse
import json
import random
import time

import numpy as np

from vidsearch.embedding.siglip import SigLIPEmbedder
from vidsearch.eval.metrics import mean_reciprocal_rank, recall_at_k
from vidsearch.indexing.store import FrameIndex
from vidsearch.utils.config import ROOT, load_config
from vidsearch.utils.device import get_device


def video_scores(Q: np.ndarray, F: np.ndarray, frame_video: list[str], pool: str = "max"):
    """Score every (query, video) pair by pooling similarity over that video's frames.

    pool: "max"  = best single frame
          "mean" = average over all frames
          "topK" = average of the K best frames (e.g. "top3")
    Frames of one video must be contiguous (index_videos.py adds them that way).
    Returns (scores [n_queries, n_videos], video_names).
    """
    names, starts = [], []
    for i, v in enumerate(frame_video):
        if not names or names[-1] != v:
            names.append(v)
            starts.append(i)
    assert len(set(names)) == len(names), "frames of a video are not contiguous"
    bounds = starts + [len(frame_video)]
    sims = Q @ F.T  # [n_queries, n_frames]

    if pool == "max":
        return np.maximum.reduceat(sims, starts, axis=1), names
    if pool == "mean":
        return np.add.reduceat(sims, starts, axis=1) / np.diff(bounds), names
    if pool.startswith("top"):
        k = int(pool[3:])
        cols = [np.sort(sims[:, s:e], axis=1)[:, -k:].mean(axis=1)
                for s, e in zip(bounds[:-1], bounds[1:])]
        return np.stack(cols, axis=1), names
    raise ValueError(f"unknown pool: {pool}")


def entity_scores(Q: np.ndarray, E: np.ndarray, crop_video: list[str], names: list[str]) -> np.ndarray:
    """Best crop score per (query, video); videos that have no crops get -1."""
    col = {n: i for i, n in enumerate(names)}
    sims = Q @ E.T  # [n_queries, n_crops]
    out = np.full((Q.shape[0], len(names)), -1.0, dtype=sims.dtype)
    by_video: dict[str, list[int]] = {}
    for j, v in enumerate(crop_video):
        if v in col:
            by_video.setdefault(v, []).append(j)
    for v, js in by_video.items():
        out[:, col[v]] = sims[:, js].max(axis=1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="msrvtt", help="index name")
    ap.add_argument("--pool", default="max", help="max | mean | topK (e.g. top3)")
    ap.add_argument("--entities", default=None, help="entity index to fuse in, e.g. msrvtt_entities")
    args = ap.parse_args()

    cfg = load_config()
    queries = json.loads((ROOT / "data/benchmarks/msrvtt/test_1k.json").read_text())
    index = FrameIndex.load(ROOT / cfg["paths"]["indexes"] / args.name)
    F = index.index.reconstruct_n(0, len(index))           # all frame vectors back out of FAISS
    frame_video = [m["video"] for m in index.meta]

    emb = SigLIPEmbedder(cfg["embedding"]["model"], get_device(cfg["device"]["use_cuda"]),
                         cfg["device"]["fp16"])
    caps = [q["caption"] for q in queries]
    t0 = time.perf_counter()
    Q = np.concatenate([emb.embed_text(caps[i:i + 64]) for i in range(0, len(caps), 64)])
    print(f"embedded {len(caps)} captions in {time.perf_counter() - t0:.1f}s")

    scores, names = video_scores(Q, F, frame_video, args.pool)
    if args.entities:  # fuse: a video scores the better of its pooled frame score and its best crop
        E_index = FrameIndex.load(ROOT / cfg["paths"]["indexes"] / args.entities)
        E = E_index.index.reconstruct_n(0, len(E_index))
        scores = np.maximum(scores, entity_scores(Q, E, [m["video"] for m in E_index.meta], names))
    col = {n: i for i, n in enumerate(names)}
    keep = [i for i, q in enumerate(queries) if q["video"] in col]
    if len(keep) < len(queries):
        print(f"WARNING: {len(queries) - len(keep)} queries skipped (video not in index)")

    S = scores[keep]
    gt = np.array([col[queries[i]["video"]] for i in keep])
    gt_score = S[np.arange(len(keep)), gt]
    ranks = (1 + (S > gt_score[:, None]).sum(axis=1)).tolist()  # rank of the correct video

    res = {
        "index": args.name, "pool": args.pool, "entities": args.entities,
        "n_videos": len(names), "n_frames": len(index),
        "n_queries": len(keep),
        "recall@1": recall_at_k(ranks, 1), "recall@5": recall_at_k(ranks, 5),
        "recall@10": recall_at_k(ranks, 10),
        "median_rank": float(np.median(ranks)), "mrr": mean_reciprocal_rank(ranks),
    }
    print(f"\n{res['n_queries']} queries over {res['n_videos']} videos "
          f"(random guessing would give R@1 = {1 / res['n_videos']:.3f})")
    for k in ("recall@1", "recall@5", "recall@10", "median_rank", "mrr"):
        print(f"  {k:12s} {res[k]:.3f}")

    # keep every failure (rank > 10) for later error analysis
    failures = [{"query": queries[i]["caption"], "gt": queries[i]["video"], "rank": r,
                 "top1": names[int(S[j].argmax())]}
                for j, (i, r) in enumerate(zip(keep, ranks)) if r > 10]
    print(f"\n{len(failures)} queries had the correct video outside the top 10. Examples:")
    random.Random(0).shuffle(failures)
    for f in failures[:5]:
        print(f'  rank {f["rank"]:4d}  "{f["query"][:70]}"  (want {f["gt"]}, got {f["top1"]})')

    out = ROOT / "experiments" / "results"
    out.mkdir(parents=True, exist_ok=True)
    suffix = ("" if args.pool == "max" else f"_{args.pool}") + ("_fused" if args.entities else "")
    (out / f"{args.name}{suffix}_eval.json").write_text(json.dumps(res, indent=2))
    (out / f"{args.name}{suffix}_failures.json").write_text(json.dumps(failures, indent=1))
        # every query's rank (keyed by the correct video; 1k-A has one query per video),
    # so two runs can be compared query by query
    (out / f"{args.name}{suffix}_ranks.json").write_text(
        json.dumps({queries[i]["video"]: r for i, r in zip(keep, ranks)}))
    print(f"\nsaved results -> {out}")


if __name__ == "__main__":
    main()