# vidsearch

Natural-language, entity-aware video search engine built for a 4 GB GPU.

## Setup

```bash
# 1. activate the venv
#    Windows (PowerShell):  .venv\Scripts\Activate.ps1
#    Windows (cmd):         .venv\Scripts\activate.bat
#    Linux/macOS:           source .venv/bin/activate

# 2. install PyTorch with CUDA (check your driver with `nvidia-smi`)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 3. install the rest + the project itself (editable)
pip install -r requirements-dev.txt
pip install -e .

# 4. verify
python scripts/check_env.py
```

## Layout

| Path | Purpose |
|---|---|
| `src/vidsearch/` | All library code, one subpackage per pipeline stage |
| `configs/` | YAML configs, no hardcoded paths or hyperparameters in code |
| `data/` | Videos, frames, benchmarks (git-ignored) |
| `artifacts/` | Cached embeddings, FAISS indexes, tracks (git-ignored) |
| `experiments/results/` | Metrics per run, source for the README tables |
| `app/` | Web UI |
| `scripts/` | CLI entry points (index video, run eval, ...) |

## Roadmap

- [ ] W1-2 Baseline: uniform sampling + SigLIP + FAISS, Recall@K
- [ ] W3-4 Adaptive frame sampling + ablation
- [ ] W5-6 Tracking + entity-aware retrieval + re-ranking
- [ ] W7 Temporal grounding (segments, IoU)
- [ ] W8 FastAPI + UI + Docker + latency report
- [ ] W9-10 Error analysis, write-up, demo video
# VideoSearch
