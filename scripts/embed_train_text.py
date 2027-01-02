"""Embed all training captions with SigLIP's text tower and cache them.

Run: python scripts/embed_train_text.py
"""
import json
import time

import numpy as np
from tqdm import tqdm

from vidsearch.embedding.siglip import SigLIPEmbedder
from vidsearch.utils.config import ROOT, load_config
from vidsearch.utils.device import get_device


def main():
    cfg = load_config()
    out = ROOT / cfg["paths"]["embeddings"] / "train_text.npy"
    if out.exists():
        print(f"already done: {out}")
        return
    pairs = json.loads((ROOT / "data/benchmarks/msrvtt/train_pairs.json").read_text())
    caps = [p["caption"] for p in pairs]
    emb = SigLIPEmbedder(cfg["embedding"]["model"], get_device(cfg["device"]["use_cuda"]),
                         cfg["device"]["fp16"])
    t0 = time.perf_counter()
    chunks = [emb.embed_text(caps[i:i + 256]) for i in tqdm(range(0, len(caps), 256), desc="captions")]
    arr = np.concatenate(chunks).astype(np.float32)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, arr)
    print(f"{arr.shape[0]} captions -> {out}  ({time.perf_counter() - t0:.0f}s)")


if __name__ == "__main__":
    main()