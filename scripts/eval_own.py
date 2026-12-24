"""Evaluate video-level retrieval on our own clips.

Run: python scripts/eval_own.py [--mode frames|entities|fused]
  frames   : frame index only (the baseline)
  entities : crop (entity) index only
  fused    : each video scores the better of its best frame and its best crop
"""
import argparse
import json

from vidsearch.embedding.siglip import SigLIPEmbedder
from vidsearch.eval.metrics import first_correct_rank, mean_reciprocal_rank, recall_at_k
from vidsearch.indexing.store import FrameIndex
from vidsearch.utils.config import ROOT, load_config
from vidsearch.utils.device import get_device

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["frames", "entities", "fused"], default="frames")
args = ap.parse_args()

cfg = load_config()
emb = SigLIPEmbedder(cfg["embedding"]["model"], get_device(cfg["device"]["use_cuda"]),
                     cfg["device"]["fp16"])
idx_dir = ROOT / cfg["paths"]["indexes"]
frame_index = FrameIndex.load(idx_dir / "baseline") if args.mode != "entities" else None
entity_index = FrameIndex.load(idx_dir / "entities") if args.mode != "frames" else None
queries = json.loads((ROOT / "configs" / "own_queries.json").read_text())


def best_per_video(index: FrameIndex, q) -> dict[str, float]:
    """Best score per video, from searching the whole index."""
    best: dict[str, float] = {}
    for h in index.search(q, k=len(index)):      # hits come sorted, best first
        best.setdefault(h["video"], h["score"])
    return best


def rank_videos(query: str) -> list[tuple[str, float]]:
    """Videos sorted best-first; a video's score is its best frame and/or best crop."""
    q = emb.embed_text([query])[0]
    parts = []
    if frame_index is not None:
        parts.append(best_per_video(frame_index, q))
    if entity_index is not None:
        parts.append(best_per_video(entity_index, q))
    scores = {v: max(p.get(v, -1.0) for p in parts) for v in set().union(*parts)}
    return sorted(scores.items(), key=lambda kv: -kv[1])


ranks, pos_scores, neg_scores = [], [], []
for item in queries:
    q, expected = item["query"], item["expected"]
    ranked = rank_videos(q)
    names = [v for v, _ in ranked]
    top3 = "  ".join(f"{v}({s:.3f})" for v, s in ranked[:3])

    if not expected:  # negative query: nothing should match
        neg_scores.append(ranked[0][1])
        print(f"[neg ] {q[:52]:52s} best={ranked[0][1]:.3f}  {top3}")
        continue

    rank = first_correct_rank(names, expected)
    ranks.append(rank)
    found = [s for v, s in ranked if v in expected]
    if found:
        pos_scores.append(max(found))
    mark = "OK" if rank == 1 else (f"rk{rank}" if rank else "miss")
    print(f"[{mark:<4s}] {q[:52]:52s} {top3}")

res = {
    "mode": args.mode,
    "n_videos": len({m["video"] for ix in (frame_index, entity_index) if ix for m in ix.meta}),
    "n_queries": len(ranks),
    "recall@1": recall_at_k(ranks, 1),
    "recall@3": recall_at_k(ranks, 3),
    "mrr": mean_reciprocal_rank(ranks),
}
print(f"\n--- summary ({args.mode}, {len(ranks)} positive queries) ---")
print(f"Recall@1 : {res['recall@1']:.2f}")
print(f"Recall@3 : {res['recall@3']:.2f}")
print(f"MRR      : {res['mrr']:.2f}")
if neg_scores and pos_scores:
    print(f"Lowest score of a correct match : {min(pos_scores):.3f}")
    print(f"Highest score of a negative     : {max(neg_scores):.3f}")

out = ROOT / "experiments" / "results"
out.mkdir(parents=True, exist_ok=True)
suffix = "" if args.mode == "frames" else f"_{args.mode}"
(out / f"own_eval{suffix}.json").write_text(json.dumps(res, indent=2))