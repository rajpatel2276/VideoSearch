"""Learn how to fuse frame and crop evidence, with honest cross-validated evaluation.

Run: python scripts/learn_fusion.py [--name msrvtt] [--entities msrvtt_entities] [--folds 5]
"""
import argparse
import json

import numpy as np

from vidsearch.embedding.siglip import SigLIPEmbedder
from vidsearch.eval.metrics import mean_reciprocal_rank, recall_at_k
from vidsearch.eval.stats import paired_bootstrap_ci, rank_of
from vidsearch.indexing.store import FrameIndex
from vidsearch.retrieval.fusion import FEATURES, build_features, fit_fusion
from vidsearch.utils.config import ROOT, load_config
from vidsearch.utils.device import get_device

# hyper-parameters, fixed in advance and NOT tuned on the results
FIT = dict(l2=1e-3, lr=0.05, steps=400)
IDX = {f: i for i, f in enumerate(FEATURES)}
FEATURE_SETS = {
    "learned: frame features only": ["f_max", "f_mean", "f_top3"],
    "learned: + object crops": ["f_max", "f_mean", "f_top3", "c_obj", "has_obj"],
    "learned: + person crops": ["f_max", "f_mean", "f_top3", "c_person", "has_person"],
    "learned: + all crop features": FEATURES,
}


def cross_val_ranks(X, gt, cols, k, seed=0):
    """Out-of-fold ranks: every query is ranked by a model that never saw it in training."""
    folds = np.array_split(np.random.default_rng(seed).permutation(len(gt)), k)
    ranks = np.zeros(len(gt), dtype=int)
    for f in range(k):
        te = folds[f]
        tr = np.concatenate([folds[g] for g in range(k) if g != f])
        model = fit_fusion(X[tr][:, :, cols], gt[tr], **FIT)
        ranks[te] = rank_of(model.score(X[te][:, :, cols]), gt[te])
    return ranks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="msrvtt")
    ap.add_argument("--entities", default="msrvtt_entities")
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    cfg = load_config()
    idx_dir = ROOT / cfg["paths"]["indexes"]
    queries = json.loads((ROOT / "data/benchmarks/msrvtt/test_1k.json").read_text())
    f_index, e_index = FrameIndex.load(idx_dir / args.name), FrameIndex.load(idx_dir / args.entities)
    F = f_index.index.reconstruct_n(0, len(f_index))
    E = e_index.index.reconstruct_n(0, len(e_index))

    emb = SigLIPEmbedder(cfg["embedding"]["model"], get_device(cfg["device"]["use_cuda"]),
                         cfg["device"]["fp16"])
    caps = [q["caption"] for q in queries]
    Q = np.concatenate([emb.embed_text(caps[i:i + 64]) for i in range(0, len(caps), 64)])

    X, names, raw = build_features(Q, F, [m["video"] for m in f_index.meta],
                                   E, [m["video"] for m in e_index.meta],
                                   [m["cls"] for m in e_index.meta])
    col = {n: i for i, n in enumerate(names)}
    keep = [i for i, q in enumerate(queries) if q["video"] in col]
    X, raw = X[keep], {k: v[keep] for k, v in raw.items()}
    gt = np.array([col[queries[i]["video"]] for i in keep])
    print(f"{len(keep)} queries x {len(names)} videos x {len(FEATURES)} features")

    best_crop = np.maximum(raw["c_obj"], raw["c_person"])
    results = {  # name -> per-query ranks
        "frames only (top-3 mean)": rank_of(raw["f_top3"], gt),
        "crops only (best crop)": rank_of(best_crop, gt),
        "hand-made rule: max(frames, crop)": rank_of(np.maximum(raw["f_top3"], best_crop), gt),
    }
    for name, feats in FEATURE_SETS.items():
        results[name] = cross_val_ranks(X, gt, [IDX[f] for f in feats], args.folds)

    base = results["frames only (top-3 mean)"]
    print(f"\n{'method':36s} {'R@1':>6s} {'R@5':>6s} {'R@10':>6s} {'MedR':>5s} {'MRR':>6s}   change in R@1 vs frames-only (95% CI)")
    table = {}
    for name, r in results.items():
        row = {"recall@1": recall_at_k(r, 1), "recall@5": recall_at_k(r, 5),
               "recall@10": recall_at_k(r, 10), "median_rank": float(np.median(r)),
               "mrr": mean_reciprocal_rank(r)}
        if r is base:
            ci = "(baseline)"
        else:
            d, lo, hi = paired_bootstrap_ci(base == 1, r == 1)
            row["r1_change"], row["ci"] = d, [lo, hi]
            ci = f"{100 * d:+5.1f} pts  [{100 * lo:+5.1f}, {100 * hi:+5.1f}]"
        table[name] = row
        print(f"{name:36s} {row['recall@1']:6.3f} {row['recall@5']:6.3f} {row['recall@10']:6.3f} "
              f"{row['median_rank']:5.1f} {row['mrr']:6.3f}   {ci}")

    # fit once on ALL queries, only to look at what the model learned (not used for the scores above)
    cols = [IDX[f] for f in FEATURES]
    model = fit_fusion(X[:, :, cols], gt, **FIT)
    print(f"\nWhat the full model learned (weights on standardised features; train loss "
          f"{model.final_loss:.3f}, chance = {np.log(len(names)):.3f}):")
    for f, w in sorted(zip(FEATURES, model.w), key=lambda x: -abs(x[1])):
        print(f"  {f:12s} {w:+.3f}")

    out = ROOT / "experiments" / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / "learned_fusion.json").write_text(json.dumps({
        "folds": args.folds, "fit": FIT, "results": table,
        "weights": dict(zip(FEATURES, map(float, model.w)))}, indent=2))


if __name__ == "__main__":
    main()