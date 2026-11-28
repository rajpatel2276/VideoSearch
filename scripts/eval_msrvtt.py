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


def video_scores(Q: np.ndarray, F: np.ndarray, frame_video: list[str]):
    """Score every (query, video) pair as the max similarity over that video's frames.

    Q: [n_queries, d] text vectors, F: [n_frames, d] frame vectors.
    Frames of one video must be contiguous (index_videos.py adds them that way).
    Returns (scores [n_queries, n_videos], video_names).
    """
    names, starts = [], []
    for i, v in enumerate(frame_video):
        if not names or names[-1] != v:
            names.append(v)
            starts.append(i)
    assert len(set(names)) == len(names), "frames of a video are not contiguous"
    sims = Q @ F.T  # [n_queries, n_frames]
    return np.maximum.reduceat(sims, starts, axis=1), names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="msrvtt", help="index name")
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

    scores, names = video_scores(Q, F, frame_video)
    col = {n: i for i, n in enumerate(names)}
    keep = [i for i, q in enumerate(queries) if q["video"] in col]
    if len(keep) < len(queries):
        print(f"WARNING: {len(queries) - len(keep)} queries skipped (video not in index)")

    S = scores[keep]
    gt = np.array([col[queries[i]["video"]] for i in keep])
    gt_score = S[np.arange(len(keep)), gt]
    ranks = (1 + (S > gt_score[:, None]).sum(axis=1)).tolist()  # rank of the correct video

    res = {
        "index": args.name, "n_videos": len(names), "n_frames": len(index),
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
    (out / f"{args.name}_eval.json").write_text(json.dumps(res, indent=2))
    (out / f"{args.name}_failures.json").write_text(json.dumps(failures, indent=1))
    print(f"\nsaved results -> {out}")


if __name__ == "__main__":
    main()