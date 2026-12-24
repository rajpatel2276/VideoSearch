"""Detect and track objects across a video (YOLO + ByteTrack) and store them as tracks."""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Track:
    """One object followed through a video. Boxes are [x1, y1, x2, y2] in original pixels."""
    track_id: int
    cls: str
    times: list[float] = field(default_factory=list)   # seconds
    boxes: list[list[float]] = field(default_factory=list)
    confs: list[float] = field(default_factory=list)

    @property
    def start(self) -> float:
        return self.times[0]

    @property
    def end(self) -> float:
        return self.times[-1]


def _np(x) -> np.ndarray:
    """Torch tensors (CPU or GPU) and numpy arrays both become numpy."""
    return x.cpu().numpy() if hasattr(x, "cpu") else np.asarray(x)


def tracks_from_results(results, native_fps: float, stride: int, names: dict) -> list[Track]:
    """Group per-frame detections into tracks.

    `results` yields one ultralytics-style result per *processed* frame; the i-th one
    corresponds to video frame i * stride.
    """
    raw: dict[int, dict] = {}
    for i, r in enumerate(results):
        if r.boxes is None or r.boxes.id is None:   # no tracked objects in this frame
            continue
        ids = _np(r.boxes.id).astype(int)
        xyxy = _np(r.boxes.xyxy)
        cls = _np(r.boxes.cls).astype(int)
        conf = _np(r.boxes.conf)
        t = round(i * stride / native_fps, 3)
        for tid, box, c, s in zip(ids, xyxy, cls, conf):
            d = raw.setdefault(int(tid), {"times": [], "boxes": [], "confs": [], "votes": Counter()})
            d["times"].append(t)
            d["boxes"].append([round(float(v), 1) for v in box])
            d["confs"].append(round(float(s), 3))
            d["votes"][int(c)] += 1

    return [
        Track(
            track_id=tid,
            cls=names[d["votes"].most_common(1)[0][0]],  # majority vote: labels can flicker
            times=d["times"], boxes=d["boxes"], confs=d["confs"],
        )
        for tid, d in sorted(raw.items())
    ]


def track_video(path, model, fps: float = 5.0, conf: float = 0.35, imgsz: int = 640,
                tracker: str = "bytetrack.yaml", classes=None) -> list[Track]:
    """Run detection + tracking on a video at roughly `fps` frames per second."""
    cap = cv2.VideoCapture(str(path))
    native = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    stride = max(int(round(native / fps)), 1)

    # persist=False (default) -> a fresh tracker for every call, so track IDs from one
    # video never leak into the next when the same model object is reused.
    results = model.track(
        source=str(path), stream=True, tracker=tracker, conf=conf, imgsz=imgsz,
        vid_stride=stride, classes=classes, verbose=False,
    )
    return tracks_from_results(results, native, stride, model.names)


def save_tracks(tracks: list[Track], path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps([asdict(t) for t in tracks]))


def load_tracks(path) -> list[Track]:
    return [Track(**d) for d in json.loads(Path(path).read_text())]