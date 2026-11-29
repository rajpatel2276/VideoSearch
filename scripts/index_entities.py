"""Build the entity index: track objects, cut out crops, embed the crops with SigLIP.

Run: python scripts/index_entities.py [--videos DIR] [--name entities]
                                      [--per-track 2] [--max-per-class 20]
"""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from vidsearch.embedding.siglip import SigLIPEmbedder
from vidsearch.indexing.store import FrameIndex
from vidsearch.tracking.crops import cap_per_class, extract_crops, select_crops
from vidsearch.tracking.tracker import track_video
from vidsearch.utils.config import ROOT, load_config
from vidsearch.utils.device import get_device

VIDEO_EXT = {".mp4", ".avi", ".mkv", ".mov", ".webm"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default=None, help="folder of videos (default: data/raw)")
    ap.add_argument("--name", default="entities", help="index name")
    ap.add_argument("--per-track", type=int, default=2, help="crops kept per track")
    ap.add_argument("--max-per-class", type=int, default=20, help="crops per class per video")
    ap.add_argument("--imgsz", type=int, default=None, help="detector input size (default: config)")
    args = ap.parse_args()

    cfg = load_config()
    det, bs = cfg["detector"], cfg["device"]["batch_size"]
    imgsz = args.imgsz or det["imgsz"]
    vid_dir = Path(args.videos) if args.videos else ROOT / cfg["paths"]["raw_videos"]
    emb_dir = ROOT / cfg["paths"]["embeddings"]
    emb_dir.mkdir(parents=True, exist_ok=True)

    videos = sorted(p for p in vid_dir.rglob("*") if p.suffix.lower() in VIDEO_EXT)
    if not videos:
        raise SystemExit(f"No videos found in {vid_dir}")
    print(f"Found {len(videos)} videos in {vid_dir}")

    device = get_device(cfg["device"]["use_cuda"])
    yolo = embedder = index = None
    new_wall, n_new = 0.0, 0
    class_counts = Counter()

    for v in tqdm(videos, desc="videos"):
        key = f"{v.stem}_ent_s{imgsz}_c{det['conf']}_p{args.per_track}_m{args.max_per_class}"
        cache = emb_dir / f"{key}.npz"
        if cache.exists():
            d = np.load(cache)
            ts, emb, tids, clss = d["ts"], d["emb"], d["track_ids"], d["cls"]
        else:
            if yolo is None:  # load models lazily: a fully cached run needs neither
                from ultralytics import YOLO

                yolo = YOLO(det["weights"])
                embedder = SigLIPEmbedder(cfg["embedding"]["model"], device, cfg["device"]["fp16"])
            t0 = time.perf_counter()
            tracks = track_video(v, yolo, fps=det["fps"], conf=det["conf"],
                                 imgsz=imgsz, tracker=det["tracker"])
            refs = cap_per_class(select_crops(tracks, per_track=args.per_track), args.max_per_class)
            crops = extract_crops(v, refs)
            pairs = [(r, c) for r, c in zip(refs, crops) if c is not None]
            if pairs:
                emb = np.concatenate([embedder.embed_images([c for _, c in pairs[i:i + bs]])
                                      for i in range(0, len(pairs), bs)])
            else:
                emb = np.zeros((0, 1), np.float32)  # marker: this video has no usable crops
            ts = np.array([r.t for r, _ in pairs], dtype=np.float64)
            tids = np.array([r.track_id for r, _ in pairs], dtype=np.int64)
            clss = np.array([r.cls for r, _ in pairs], dtype="<U32")
            np.savez(cache, ts=ts, emb=emb, track_ids=tids, cls=clss)
            new_wall += time.perf_counter() - t0
            n_new += 1

        if len(ts) == 0:
            continue
        if index is None:
            index = FrameIndex(emb.shape[1])
        index.add(emb, v.name, ts,
                  extra=[{"track_id": int(i), "cls": str(c)} for i, c in zip(tids, clss)])
        class_counts.update(clss.tolist())

    if index is None:
        raise SystemExit("No crops were produced for any video.")
    out = ROOT / cfg["paths"]["indexes"] / args.name
    index.save(out)
    print(f"Entity index: {len(index)} crops from {len(videos)} videos -> {out}")
    print("crops per class:", dict(class_counts.most_common()))

    stats = {
        "n_videos": len(videos), "n_crops": len(index),
        "crops_per_class": dict(class_counts.most_common()),
        "videos_processed_this_run": n_new,
        "wall_seconds_this_run": round(new_wall, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)
        if torch.cuda.is_available() else None,
    }
    if n_new:  # a fully cached run has no timing data; don't overwrite the real stats
        res = ROOT / "experiments" / "results"
        res.mkdir(parents=True, exist_ok=True)
        (res / f"entity_stats_{args.name}.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()