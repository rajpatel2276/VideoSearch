"""Dev check for the SigLIP embedder. Run: python scripts/test_embed.py"""
import time

import torch

from vidsearch.embedding.siglip import SigLIPEmbedder
from vidsearch.sampling.uniform import sample_uniform
from vidsearch.utils.config import load_config
from vidsearch.utils.device import get_device

cfg = load_config()
dev = get_device(cfg["device"]["use_cuda"])
emb = SigLIPEmbedder(cfg["embedding"]["model"], dev, cfg["device"]["fp16"])

frames = [f for _, f in sample_uniform("data/raw/test.mp4", fps=1.0)]

t0 = time.perf_counter()
img = emb.embed_images(frames)
print("image emb:", img.shape, "| self-dot (should be 1.0):", round(float(img[0] @ img[0]), 3),
      f"| {time.perf_counter() - t0:.2f}s")

texts = [
    # should score HIGH (really in the clip)
    "a crowd of people crossing a street",
    "a busy pedestrian crossing in a city at dusk",
    "people walking across a zebra crossing",
    "a red suitcase",
    # should score LOW (not in the clip)
    "a dog running on a beach",
    "an empty room",
    "a plate of food on a table",
    "a snowy mountain",
]
txt = emb.embed_text(texts)
scores = (img @ txt.T).mean(0)
for t, s in sorted(zip(texts, scores), key=lambda x: -x[1]):
    print(f"{s:7.3f}  {t}")

print("peak VRAM (GB):", round(torch.cuda.max_memory_allocated() / 1e9, 2))