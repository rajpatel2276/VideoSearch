"""Evaluate video-level retrieval on our own clips. Run: python scripts/eval_own.py"""
import json

from vidsearch.embedding.siglip import SigLIPEmbedder
from vidsearch.indexing.store import FrameIndex
from vidsearch.utils.config import ROOT, load_config
from vidsearch.utils.device import get_device

cfg = load_config()
emb = SigLIPEmbedder(cfg["embedding"]["model"], get_device(cfg["device"]["use_cuda"]),
                     cfg["device"]["fp16"])
index = FrameIndex.load(ROOT / "artifacts" / "indexes" / "baseline")
queries = json.loads((ROOT / "configs" / "own_queries.json").read_text())


def rank_videos(query: str) -> list[dict]:
    """Rank videos by their single best-matching frame."""
    hits = index.search(emb.embed_text([query])[0], k=len(index))  # hits come sorted by score
    best: dict[str, dict] = {}
    for h in hits:
        best.setdefault(h["video"], h)  # first occurrence = highest score
    return list(best.values())


r1 = r3 = mrr = 0.0
n_pos = 0
pos_scores, neg_scores = [], []

for item in queries:
    q, expected = item["query"], item["expected"]
    ranked = rank_videos(q)
    names = [h["video"] for h in ranked]
    top3 = "  ".join(f"{h['video']}({h['score']:.3f})" for h in ranked[:3])

    if not expected:  # negative query: nothing should match
        neg_scores.append(ranked[0]["score"])
        print(f"[neg ] {q[:52]:52s} best={ranked[0]['score']:.3f}  {top3}")
        continue

    ranks = [names.index(e) + 1 for e in expected if e in names]
    rank = min(ranks) if ranks else len(names) + 1
    best_expected = max(h["score"] for h in ranked if h["video"] in expected)
    pos_scores.append(best_expected)
    n_pos += 1
    r1 += rank == 1
    r3 += rank <= 3
    mrr += 1 / rank
    mark = "OK  " if rank == 1 else f"rk{rank:<2d}"
    print(f"[{mark}] {q[:52]:52s} {top3}")

print("\n--- summary (positive queries:", n_pos, ") ---")
print(f"Recall@1 : {r1 / n_pos:.2f}")
print(f"Recall@3 : {r3 / n_pos:.2f}")
print(f"MRR      : {mrr / n_pos:.2f}")
if neg_scores:
    print(f"Lowest score of a correct match : {min(pos_scores):.3f}")
    print(f"Highest score of a negative     : {max(neg_scores):.3f}")

out = ROOT / "experiments" / "results"
out.mkdir(parents=True, exist_ok=True)
(out / "own_eval.json").write_text(json.dumps({
    "n_videos": len({m["video"] for m in index.meta}), "n_frames": len(index),
    "n_queries": n_pos, "recall@1": r1 / n_pos, "recall@3": r3 / n_pos, "mrr": mrr / n_pos,
}, indent=2))