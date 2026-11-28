"""Sanity-check the environment. Run: python scripts/check_env.py"""
import importlib

import torch

print(f"torch      : {torch.__version__}")
print(f"CUDA avail : {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU        : {torch.cuda.get_device_name(0)}")
    free, total = torch.cuda.mem_get_info()
    print(f"VRAM       : {free / 1e9:.2f} free / {total / 1e9:.2f} GB total")

for mod in ["transformers", "open_clip", "faiss", "ultralytics", "cv2",
            "av", "scenedetect", "fastapi", "yaml", "vidsearch"]:
    try:
        m = importlib.import_module(mod)
        print(f"[ok] {mod} {getattr(m, '__version__', '')}")
    except Exception as e:
        print(f"[!!] {mod}: {e}")
