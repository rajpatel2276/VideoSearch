"""Train the query-side adapter on the MSR-VTT 9k training split; evaluate on the 1k-A test set.

Run: python scripts/train_adapter.py [--steps 3000] [--batch 256] [--hidden 1024] [--lr 1e-3]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from eval_msrvtt import video_scores  # same scoring code as the evaluation (scripts/ is on sys.path)
from vidsearch.embedding.siglip import SigLIPEmbedder
from vidsearch.eval.metrics import mean_reciprocal_rank, recall_at_k
from vidsearch.eval.stats import paired_bootstrap_ci, rank_of
from vidsearch.indexing.store import FrameIndex
from vidsearch.retrieval.adapter import build_caption_table, save_adapter, train_adapter
from vidsearch.utils.config import ROOT, load_config
from vidsearch.utils.device import get_device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--frames", type=int, default=4, help="random frames averaged per training video")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--val-videos", type=int, default=500, help="training videos held out for validation")
    ap.add_argument("--val-caps", type=int, default=5, help="captions per validation video")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = load_config()
    device = get_device(cfg["device"]["use_cuda"])
    fps = cfg["sampling"]["fps"]
    base = ROOT / "data" / "benchmarks" / "msrvtt"
    emb_dir = ROOT / cfg["paths"]["embeddings"]

    # ---------------- training data: caption vectors + frame vectors of the 9k split ----------------
    pairs = json.loads((base / "train_pairs.json").read_text())
    text_all = np.load(emb_dir / "train_text.npy")
    if len(text_all) != len(pairs):
        raise SystemExit("train_text.npy does not match train_pairs.json: rerun embed_train_text.py")
    all_videos = sorted({p["video"] for p in pairs})
    kept, chunks, starts, counts, offset = [], [], [], [], 0
    for v in all_videos:
        f = emb_dir / f"{Path(v).stem}_fps{fps}.npz"
        if not f.exists():
            continue
        e = np.load(f)["emb"]
        if len(e) == 0:
            continue
        kept.append(v)
        chunks.append(e)
        starts.append(offset)
        counts.append(len(e))
        offset += len(e)
    print(f"{len(kept)} of {len(all_videos)} training videos have frame embeddings")
    if len(kept) < 0.9 * len(all_videos):
        raise SystemExit("Embed the training videos first (scripts/index_videos.py --videos "
                         "data/benchmarks/msrvtt/train_videos --name msrvtt_train)")
    frames = np.concatenate(chunks).astype(np.float32)
    starts, counts = np.array(starts), np.array(counts)

    vidx = {v: i for i, v in enumerate(kept)}
    pair_video = np.array([vidx.get(p["video"], -1) for p in pairs])
    rows = np.nonzero(pair_video >= 0)[0]                      # captions whose video we have
    table, cap_counts = build_caption_table(pair_video[rows], len(kept))
    table = np.where(table >= 0, rows[np.maximum(table, 0)], -1)   # back to row numbers in text_all
    print(f"{frames.shape[0]} frames, {len(rows)} captions, "
          f"{frames.shape[0] / len(kept):.1f} frames per video")

    # hold out some TRAINING videos to decide when to stop; the test set is touched once, at the end
    perm = np.random.default_rng(args.seed).permutation(len(kept))
    val_videos = np.sort(perm[:args.val_videos])
    train_videos = np.sort(perm[args.val_videos:])
    val_rows, val_gt = [], []
    for j, v in enumerate(val_videos):
        r = table[v][:cap_counts[v]][:args.val_caps]
        val_rows.extend(r.tolist())
        val_gt.extend([j] * len(r))
    val_text, val_gt = text_all[val_rows], np.array(val_gt)
    val_F = np.concatenate([frames[starts[v]:starts[v] + counts[v]] for v in val_videos])
    val_frame_video = [kept[v] for v in val_videos for _ in range(counts[v])]

    def val_fn(adapter):
        scores, _ = video_scores(adapter.adapt(val_text), val_F, val_frame_video, "top3")
        return float(np.mean(rank_of(scores, val_gt) == 1))

    # ---------------- train ----------------
    print(f"training on {len(train_videos)} videos, validating on {len(val_videos)} held-out ones "
          f"({len(val_gt)} captions), device {device}")
    adapter, hist = train_adapter(
        torch.from_numpy(text_all).to(device), torch.from_numpy(frames).to(device),
        starts, counts, table, cap_counts, train_videos, val_fn,
        steps=args.steps, batch=args.batch, k_frames=args.frames, lr=args.lr,
        weight_decay=args.wd, hidden=args.hidden, dropout=args.dropout,
        eval_every=args.eval_every, seed=args.seed, device=device)
    (ROOT / "artifacts" / "models").mkdir(parents=True, exist_ok=True)
    save_adapter(adapter, ROOT / "artifacts" / "models" / "text_adapter.pt")

    # ---------------- the one-time test on MSR-VTT 1k-A ----------------
    queries = json.loads((base / "test_1k.json").read_text())
    emb = SigLIPEmbedder(cfg["embedding"]["model"], device, cfg["device"]["fp16"])
    caps = [q["caption"] for q in queries]
    Q = np.concatenate([emb.embed_text(caps[i:i + 64]) for i in range(0, len(caps), 64)])
    index = FrameIndex.load(ROOT / cfg["paths"]["indexes"] / "msrvtt")
    F = index.index.reconstruct_n(0, len(index))
    fv = [m["video"] for m in index.meta]
    Qa = adapter.adapt(Q)

    ranks = {}
    for pool in ("top3", "mean"):
        for label, Qx in (("zero-shot", Q), ("adapted", Qa)):
            S, names = video_scores(Qx, F, fv, pool)
            col = {n: i for i, n in enumerate(names)}
            keep = [i for i, q in enumerate(queries) if q["video"] in col]
            gt = np.array([col[queries[i]["video"]] for i in keep])
            ranks[(pool, label)] = rank_of(S[keep], gt)

    print(f"\n{'pooling':8s} {'model':10s} {'R@1':>6s} {'R@5':>6s} {'R@10':>6s} {'MedR':>5s} {'MRR':>6s}"
          f"   change in R@1 vs zero-shot (95% CI)")
    table_out = {}
    for (pool, label), r in ranks.items():
        row = {"recall@1": recall_at_k(r, 1), "recall@5": recall_at_k(r, 5),
               "recall@10": recall_at_k(r, 10), "median_rank": float(np.median(r)),
               "mrr": mean_reciprocal_rank(r)}
        if label == "zero-shot":
            ci = "(baseline)"
        else:
            d, lo, hi = paired_bootstrap_ci(ranks[(pool, "zero-shot")] == 1, r == 1)
            row["r1_change"], row["ci"] = d, [lo, hi]
            ci = f"{100 * d:+5.1f} pts  [{100 * lo:+5.1f}, {100 * hi:+5.1f}]"
        table_out[f"{pool}/{label}"] = row
        print(f"{pool:8s} {label:10s} {row['recall@1']:6.3f} {row['recall@5']:6.3f} "
              f"{row['recall@10']:6.3f} {row['median_rank']:5.1f} {row['mrr']:6.3f}   {ci}")

    out = ROOT / "experiments" / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / "adapter_eval.json").write_text(json.dumps({"args": vars(args), "test": table_out}, indent=2))
    (out / "adapter_train.json").write_text(json.dumps(
        [{"step": s, "train_loss": None if l != l else l, "val_r1": v} for s, l, v in hist], indent=2))


if __name__ == "__main__":
    main()