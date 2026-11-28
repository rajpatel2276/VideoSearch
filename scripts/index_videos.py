"""Build the baseline index.  Usage: python scripts/index_videos.py [--fps 1.0] [--videos DIR]"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from vidsearch.embedding.siglip import SigLIPEmbedder
from vidsearch.indexing.store import FrameIndex
from vidsearch.sampling.uniform import sample_uniform, video_info
from vidsearch.utils.config import ROOT, load_config
from vidsearch.utils.device import get_device

VIDEO_EXT = {".mp4", ".avi", ".mkv", ".mov", ".webm"}


def batched(it, n):
    ts, fr = [], []
    for t, f in it:
        ts.append(t)
        fr.append(f)
        if len(fr) == n:
            yield ts, fr
            ts, fr = [], []
    if fr:
        yield ts, fr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fps", type=float, default=None)
    ap.add_argument("--videos", type=str, default=None)
    ap.add_argument("--name", type=str, default="baseline", help="index name")
    args = ap.parse_args()

    cfg = load_config()
    fps = args.fps or cfg["sampling"]["fps"]
    bs = cfg["device"]["batch_size"]
    vid_dir = Path(args.videos) if args.videos else ROOT / cfg["paths"]["raw_videos"]
    emb_dir = ROOT / cfg["paths"]["embeddings"]
    emb_dir.mkdir(parents=True, exist_ok=True)

    videos = sorted(p for p in vid_dir.rglob("*") if p.suffix.lower() in VIDEO_EXT)
    if not videos:
        raise SystemExit(f"No videos found in {vid_dir}")
    print(f"Found {len(videos)} videos in {vid_dir}")

    device = get_device(cfg["device"]["use_cuda"])
    embedder = None
    index = None
    new_video_sec, new_wall_sec, new_frames = 0.0, 0.0, 0

    for v in tqdm(videos, desc="videos"):
        cache = emb_dir / f"{v.stem}_fps{fps}.npz"
        if cache.exists():
            data = np.load(cache)
            ts, emb = data["ts"], data["emb"]
        else:
            if embedder is None:
                embedder = SigLIPEmbedder(cfg["embedding"]["model"], device, cfg["device"]["fp16"])
            t0 = time.perf_counter()
            ts_all, emb_all = [], []
            for ts_b, frames in batched(sample_uniform(v, fps), bs):
                emb_all.append(embedder.embed_images(frames))
                ts_all.extend(ts_b)
            if not emb_all:
                print(f"  skipped (no frames): {v.name}")
                continue
            ts, emb = np.array(ts_all), np.concatenate(emb_all)
            np.savez(cache, ts=ts, emb=emb)
            new_wall_sec += time.perf_counter() - t0
            new_video_sec += video_info(v)["duration"]
            new_frames += len(ts)
        if index is None:
            index = FrameIndex(emb.shape[1])
        index.add(emb, v.name, ts)

    out = ROOT / cfg["paths"]["indexes"] / args.name
    index.save(out)
    print(f"Index: {len(index)} frames from {len(videos)} videos -> {out}")

    stats = {
        "fps": fps, "n_videos": len(videos), "n_frames_indexed": len(index),
        "newly_embedded_frames": new_frames,
        "newly_embedded_video_seconds": round(new_video_sec, 1),
        "embedding_wall_seconds": round(new_wall_sec, 1),
        "realtime_factor": round(new_video_sec / new_wall_sec, 2) if new_wall_sec else None,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)
        if torch.cuda.is_available() else None,
    }
    res = ROOT / "experiments" / "results"
    res.mkdir(parents=True, exist_ok=True)
    if new_frames:  # a fully cached run has no timing data, so don't overwrite the stats file
        (res / f"index_stats_{args.name}.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
