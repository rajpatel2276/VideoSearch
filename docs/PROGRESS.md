# vidsearch: Project Progress Log

*Last updated: 28 Nov 2026 · Status: Stages 1-2 of 8 complete*

## 1. What we are building

**vidsearch** is a natural-language search engine for video. You type a sentence such as
"a crowd crossing a street at dusk" and the system returns the exact video file and time
range where that happens, without anyone tagging the footage by hand.

It is designed to run **entirely on a laptop** (RTX 3050 with 4 GB VRAM, 16 GB RAM), which
is the main engineering constraint and the main selling point: no cloud GPUs, no footage
leaving the machine.

### Why this is more than a CLIP demo
Most "CLIP over video" projects embed frames and stop. This project is aimed at three
harder problems:

1. **Entity-aware search**: track people and vehicles across frames so queries can be about
   *who did what*, not just whole-frame similarity.
2. **Temporal grounding**: return a start/end segment, not a single frame, and evaluate it
   with IoU against ground truth.
3. **Efficiency**: adaptive frame sampling so hours of footage index in minutes on a
   4 GB GPU, with a measured accuracy-vs-speed tradeoff.

## 2. Architecture

```
video -> [sampling] -> frames + timestamps -> [embedding] -> vectors
      -> [indexing: FAISS] -> searchable store
query text -> [embedding] -> vector -> [retrieval] -> frame hits -> [merge] -> time segments
```

| Stage | Package | Role |
|---|---|---|
| Sampling | `src/vidsearch/sampling/` | Decode video, keep a subset of frames with timestamps |
| Embedding | `src/vidsearch/embedding/` | SigLIP maps images and text into one shared vector space |
| Indexing | `src/vidsearch/indexing/` | FAISS inner-product index + (video, timestamp) metadata |
| Retrieval | `src/vidsearch/retrieval/` | Text query -> nearest frames -> merged segments |
| Tracking | `src/vidsearch/tracking/` | (planned) YOLO + ByteTrack entity tracks |
| Grounding | `src/vidsearch/grounding/` | (planned) segment boundaries, IoU evaluation |
| API | `src/vidsearch/api/` | (planned) FastAPI service + web UI |

## 3. Environment

- Ubuntu 24.04 on WSL2, Python 3.12, PyTorch 2.15 (CUDA 13.2 build)
- GPU: RTX 3050 Laptop, 4 GB VRAM (about 3.5 GB usable)
- Key libraries: transformers, FAISS (CPU), OpenCV, Ultralytics, FastAPI

### Setup issue worth documenting
`torch.cuda.is_available()` segfaulted at first. Cause: two Linux NVIDIA driver stacks
(550 and 590) had been installed *inside* WSL, and their stale `libcuda.so.1` shadowed the
real one that WSL provides from the Windows driver. Diagnosis: a `ctypes` call to
`/usr/lib/wsl/lib/libcuda.so.1` returned `cuInit -> 0` (GPU path fine), while `ldconfig -p`
showed a second `libcuda.so.1` in `/lib/x86_64-linux-gnu/`. Fix: purge the Linux
`nvidia-*` and `libnvidia-*` packages (keeping the CUDA toolkit) and refresh the loader
cache. Rule: inside WSL, never install a Linux NVIDIA driver.

## 4. Stage 1: Sampling + Embedding (complete)

### 4.1 Uniform frame sampler: `sampling/uniform.py`
- `sample_uniform(path, fps, max_side)` is a **generator**, so a long video is never fully
  loaded into RAM.
- Skipped frames use `cap.grab()` (decode only); only kept frames use `cap.retrieve()`.
- Frames are **resized before colour conversion** (`INTER_AREA`, long side 512 px). The
  test clip is 4K portrait (about 25 MB per frame), and SigLIP only needs 224x224.
- Timestamps are `frame_index / native_fps`; they become the jump-to-moment values.
- Verified: 5.3 s clip at 59.94 fps -> 6 frames at t = 0, 1, 2, 3, 4, 5 s.

### 4.2 SigLIP embedder: `embedding/siglip.py`
- Model: `google/siglip-base-patch16-224`, loaded in **fp16** (halves weight memory).
- Image and text vectors are **L2-normalised**, so dot product = cosine similarity, which
  is exactly what the FAISS inner-product index needs.
- Handles SigLIP's requirements: lowercase text, padded to 64 tokens.
- Tolerates different `transformers` return types (tensor vs model-output object).
- Results are moved to CPU/numpy immediately so VRAM does not grow.

### 4.3 Verification on real footage
Test clip: a crowded pedestrian crossing at dusk (people, zebra crossing, elevated
railway, a red suitcase).

| Score | Prompt | Expected |
|---|---|---|
| 0.117 | a crowd of people crossing a street | high |
| 0.116 | a busy pedestrian crossing in a city at dusk | high |
| 0.102 | people walking across a zebra crossing | high |
| -0.023 | a red suitcase | high (**missed**) |
| -0.027 | an empty room | low |
| -0.034 | a plate of food on a table | low |
| -0.039 | a snowy mountain | low |
| -0.050 | a dog running on a beach | low |

- Embedding 6 frames took 1.3 to 1.8 s; **peak VRAM 0.45 GB**.
- Scene-level prompts are cleanly separated from unrelated ones (about 0.10 vs about -0.03).
- SigLIP is trained with a sigmoid loss, so raw cosines sit near zero; only the
  *ranking* of prompts is meaningful.

### 4.4 Known limitation (measured, not assumed)
"A red suitcase" scored with the negatives. A single global embedding captures the scene
but loses small objects. This is the motivation for the entity-aware stage: embed
detector crops of people and objects and search over those.

## 5. Stage 2: Index, merge, and real pipeline (complete)

All four pieces were verified on real footage (8 clips, 131 frames at 1 fps):

- `indexing/store.py`: FAISS exact inner-product index; save/load round-trip confirmed.
- `retrieval/merge.py`: collapses neighbouring frame hits into segments
  (waterfall query -> one result, `5.mp4 [0:00-0:20]`, instead of 21 frames).
- `scripts/index_videos.py`: per-video embedding cache. First run 21.4 s for 127 s of video
  (**realtime factor about 6x**, peak VRAM 0.48 GB); a fully cached re-run takes under 1 s.
- `scripts/search.py`: text query CLI that prints merged segments with timestamps.

### Own-footage baseline v1 (`scripts/eval_own.py`, 11 positive + 2 negative queries)

| Metric | Value |
|---|---|
| Recall@1 | 0.64 |
| Recall@3 | 0.91 |
| MRR | 0.80 |

- Correct clips scored >= 0.08 on every top-1 hit; negative queries scored < 0.03.
- Misses: red suitcase (rank 4), pregnant woman (rank 2), parked scooters (rank 2),
  moving scooter (rank 2). Three of four are small/fine-grained content, which supports the
  need for the entity-aware stage; the scooter confusion is a plausible look-alike.
- Caveat: tiny set, queries written after seeing the clips, so this is a sanity check, not
  a benchmark. The query set is frozen as v1 and must not be tuned.
- Note: an earlier run included a 9th clip (`3.mp4`) that has since been removed; numbers
  above are for the current 8 clips.

## 5b. Stage 3: MSR-VTT 1k-A zero-shot baseline (complete)

Standard 1k-A test split: 1,000 videos, one caption each. Frozen SigLIP-base (fp16),
1 fps uniform sampling, video score = max similarity over its frames.

| Metric | Value |
|---|---|
| Recall@1 | 34.5% |
| Recall@5 | 58.7% |
| Recall@10 | 68.3% |
| Median rank | 3 |
| MRR | 0.462 |

- Chance level is R@1 = 0.1%.
- Indexing: 16,048 frames from 1,000 videos (4.4 h of footage) in 202 s = **78x realtime**
  on low-res MSR-VTT clips, peak VRAM 0.48 GB. For comparison, 4K phone footage ran at
  about 6x, which was likely limited by decoding, not the model (untested hypothesis).
- Caption embedding: 1,000 captions in 1.8 s.
- Not identical to published setups (usually ~12 frames, mean-pooling); comparable in spirit.
- 317 of 1,000 queries had the correct video outside the top 10; saved to
  `experiments/results/msrvtt_failures.json` for error analysis.



### Pooling ablation (no re-indexing; same index, different frame-to-video scoring)

| Pooling | R@1 | R@5 | R@10 | Median rank | MRR |
|---|---|---|---|---|---|
| max (baseline) | 34.5 | 58.7 | 68.3 | 3 | 0.462 |
| mean | 33.6 | 55.9 | 67.6 | 4 | 0.445 |
| top-2 mean | 37.0 | 60.4 | 69.9 | 3 | 0.481 |
| top-3 mean | **37.5** | **60.9** | 69.5 | 3 | **0.485** |

- Averaging all frames dilutes the informative ones; a single best frame is noisy; averaging
  the best 2-3 frames is the best of the four, about +3 points R@1 over the baseline.
- top-2 and top-3 are within noise of each other.
- Caveat: the pooling method was chosen by looking at test-split results (4 options only).

## 5c. Stage 4: Entity index (tracking + crops) (complete on own footage)

Pipeline: YOLOv8n at 1280 px + ByteTrack at 5 fps -> up to 2 best crops per track, at most 20
per class per video -> SigLIP embeddings -> second FAISS index with (video, time, track, class).

- Red-suitcase finding: at 640 px the detector saw the suitcase in 2 of 27 frames; at 1280 px
  in 18 of 27 (7% -> 67%). Lowering the confidence threshold (0.35 -> 0.15) added only junk
  detections and did not help the suitcase.
- Cost on 8 clips (127 s of mostly 4K footage): 238 crops in 28.6 s (about 4.4x realtime),
  peak VRAM 0.66 GB with YOLO and SigLIP loaded together.

Own-footage retrieval (11 positive queries, 8 videos; frozen v1 query set):

| Mode | R@1 | R@3 | MRR |
|---|---|---|---|
| frames only | 0.64 | 0.91 | 0.80 |
| crops only | 0.73 | 0.91 | 0.82 |
| fused (max of best frame, best crop) | 0.91 | 1.00 | 0.95 |

- Gains: parked scooters, moving scooter, red suitcase. No query regressed.
- Crops alone miss scene-level content (waterfall clip has no detectable objects), so the
  frame index is kept and the two are fused.
- Open issues: "pregnant woman" still rank 2; highest negative-query score rose from 0.022
  to 0.048, which narrows any fixed "no match" threshold.
- Caveats: tiny set; the entity stage was designed after seeing the suitcase failure, so
  gains target known weak spots. Needs confirmation on MSR-VTT.

## 5d. Stage 4b: Do crops help on MSR-VTT? (no)

Per-query diagnosis (`scripts/analyze_fusion.py`) and learned fusion with 5-fold cross-validation
(`scripts/learn_fusion.py`), 1,000 queries, paired bootstrap 95% intervals on R@1 change.

| Method | R@1 | Change vs frames-only [95% CI] |
|---|---|---|
| frames only (top-3 mean) | 37.5% | baseline |
| crops only | 23.0% (median rank 12) | -14.5 [-17.2, -11.6] |
| hand-made max rule | 36.0% | -1.5 [-2.9, -0.1] |
| learned, frame features only (control) | 38.2% | +0.7 [-0.7, +2.2] |
| learned, + object / person / all crop features | 38.3 / 38.2 / 38.0% | +0.8 / +0.7 / +0.5, all intervals include 0 |

- The max rule gained 19 queries and lost 34 (R@1 ranking); the right video moved down in
  428 queries and up in 114 across all ranks.
- The learned model put about 80% of its weight on frame features.
- Conclusion: crops give no measurable benefit on MSR-VTT; if any gain exists it is below
  about +2.3 pts R@1. The own-clips gain (R@1 0.64 -> 0.91, 11 queries) is exploratory.
- Untested explanations: low resolution of MSR-VTT crops; captions that describe activity.
- Limits: cross-validation splits the test set (not fresh data); linear model cannot capture
  interactions; hyper-parameters fixed in advance, not tuned.
  
## 6. Roadmap

| # | Stage | Status |
|---|---|---|
| 1 | Environment, sampler, embedder | Done |
| 2 | FAISS index + search on real footage | Done |
| 3 | Benchmark (MSR-VTT subset), Recall@1/5/10 baseline | Done |
| 4 | Adaptive frame sampling + ablation vs uniform | Planned |
| 5 | Tracking + entity crops + re-ranking | Planned |
| 6 | Temporal grounding, IoU evaluation | Planned |
| 7 | FastAPI + web UI + Docker + latency report | Planned |
| 8 | Error analysis, write-up, demo video | Planned |

## 7. Numbers to report in the final write-up
Baseline Recall@K (stage 3), indexing speed as a realtime factor, peak VRAM, query
latency, and sampling speedup vs recall lost (stage 4).