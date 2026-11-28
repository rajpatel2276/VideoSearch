"""Dev check for FrameIndex on real clips.

Run: python scripts/test_index.py "a query" "another query"
"""
import sys
import time

import numpy as np

from vidsearch.embedding.siglip import SigLIPEmbedder
from vidsearch.indexing.store import FrameIndex
from vidsearch.sampling.uniform import sample_uniform
from vidsearch.utils.config import ROOT, load_config
from vidsearch.utils.device import get_device

cfg = load_config()
dev = get_device(cfg["device"]["use_cuda"])
emb = SigLIPEmbedder(cfg["embedding"]["model"], dev, cfg["device"]["fp16"])
bs = cfg["device"]["batch_size"]

# 1. embed every clip and add it to the index
index = None
t0 = time.perf_counter()
for clip in sorted((ROOT / "data" / "raw").glob("*.mp4")):
    ts, frames = [], []
    for t, f in sample_uniform(clip, fps=cfg["sampling"]["fps"]):
        ts.append(t)
        frames.append(f)
    if not frames:
        print(f"{clip.name:12s} no frames, skipped")
        continue
    vecs = np.concatenate([emb.embed_images(frames[i:i + bs]) for i in range(0, len(frames), bs)])
    if index is None:
        index = FrameIndex(vecs.shape[1])
    index.add(vecs, clip.name, ts)
    print(f"{clip.name:12s} {len(ts):3d} frames")
print(f"embedded {len(index)} frames in {time.perf_counter() - t0:.1f}s")

# 2. save and reload, to prove persistence works
out = ROOT / "artifacts" / "indexes" / "test"
index.save(out)
index = FrameIndex.load(out)
print(f"reloaded index: {len(index)} frames from {out}")

# 3. run the queries
queries = sys.argv[1:] or ["a crowd of people crossing a street"]
for q in queries:
    t1 = time.perf_counter()
    hits = index.search(emb.embed_text([q])[0], k=5)
    ms = (time.perf_counter() - t1) * 1000
    print(f'\n"{q}"  ({ms:.0f} ms)')
    for h in hits:
        print(f"  {h['score']:.3f}  {h['video']}  t={h['t']:.0f}s")