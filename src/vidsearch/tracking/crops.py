"""Pick the best detections of each track and cut them out of the video as image crops."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from vidsearch.tracking.tracker import Track


@dataclass
class CropRef:
    """Which detection to cut out: a track, a time, and a box."""
    track_id: int
    cls: str
    t: float
    box: list[float]
    score: float


def select_crops(tracks: list[Track], per_track: int = 3, min_conf: float = 0.3,
                 min_side: int = 24, min_gap: float = 0.4) -> list[CropRef]:
    """Choose up to `per_track` good detections from each track.

    Good = confident AND big (score = conf * sqrt(box area)); boxes shorter than `min_side`
    pixels are skipped (too small to say anything about); picks are at least `min_gap`
    seconds apart so the crops show different moments, not five copies of one frame.
    """
    refs: list[CropRef] = []
    for tr in tracks:
        cands = []
        for t, (x1, y1, x2, y2), c in zip(tr.times, tr.boxes, tr.confs):
            w, h = x2 - x1, y2 - y1
            if c >= min_conf and min(w, h) >= min_side:
                cands.append((c * (w * h) ** 0.5, t, [x1, y1, x2, y2]))
        cands.sort(key=lambda x: -x[0])

        picked: list[CropRef] = []
        for score, t, box in cands:
            if len(picked) == per_track:
                break
            if all(abs(t - p.t) >= min_gap for p in picked):
                picked.append(CropRef(tr.track_id, tr.cls, t, box, score))
        refs.extend(sorted(picked, key=lambda r: r.t))
    return refs


def cap_per_class(refs: list[CropRef], n: int) -> list[CropRef]:
    """Keep at most the `n` best-scoring crops of each class.

    Without this, a crowd scene fills the index with person crops (which also score highest
    because they are big) and the small objects we actually care about get drowned out.
    """
    by_cls: dict[str, list[CropRef]] = {}
    for r in refs:
        by_cls.setdefault(r.cls, []).append(r)
    kept = [r for rs in by_cls.values() for r in sorted(rs, key=lambda r: -r.score)[:n]]
    return sorted(kept, key=lambda r: (r.t, r.track_id))


def extract_crops(video, refs: list[CropRef], pad: float = 0.1, max_side: int = 256):
    """Cut the referenced boxes out of the video. Returns RGB arrays (None if a frame failed).

    Reads the video once, front to back, and only decodes the frames we actually need.
    `pad` adds context around the box; crops are shrunk so their long side is <= max_side.
    """
    cap = cv2.VideoCapture(str(video))
    native = cap.get(cv2.CAP_PROP_FPS) or 30.0
    need: dict[int, list[int]] = {}
    for k, r in enumerate(refs):
        need.setdefault(int(round(r.t * native)), []).append(k)

    crops: list = [None] * len(refs)
    last = max(need) if need else -1
    idx = 0
    while idx <= last and cap.grab():
        if idx in need:
            ok, frame = cap.retrieve()
            if ok:
                H, W = frame.shape[:2]
                for k in need[idx]:
                    x1, y1, x2, y2 = refs[k].box
                    bw, bh = x2 - x1, y2 - y1
                    x1, x2 = max(int(x1 - pad * bw), 0), min(int(x2 + pad * bw), W)
                    y1, y2 = max(int(y1 - pad * bh), 0), min(int(y2 + pad * bh), H)
                    if x2 <= x1 or y2 <= y1:
                        continue
                    crop = frame[y1:y2, x1:x2]
                    s = min(1.0, max_side / max(crop.shape[:2]))
                    if s < 1.0:
                        crop = cv2.resize(crop, (round(crop.shape[1] * s), round(crop.shape[0] * s)),
                                          interpolation=cv2.INTER_AREA)
                    crops[k] = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        idx += 1
    cap.release()
    return crops