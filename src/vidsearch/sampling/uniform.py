"""Uniform frame sampling (the Week 1 baseline; adaptive sampling comes in Weeks 3-4)."""
from __future__ import annotations

from pathlib import Path
from typing import Iterator, Tuple

import cv2
import numpy as np


def video_info(path: str | Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
    cap.release()
    return {"fps": fps, "frames": int(n), "duration": (n / fps) if fps else 0.0}
 

def _resize(frame: np.ndarray, max_side: int) -> np.ndarray:
    h, w = frame.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1:
        return frame
    return cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)


def sample_uniform(
    path: str | Path, fps: float = 1.0, max_side: int | None = 512
) -> Iterator[Tuple[float, np.ndarray]]:
    """Yield (timestamp_seconds, RGB uint8 frame) at roughly `fps` frames per second.

    Uses grab() for skipped frames so we only pay the colour-conversion cost for kept ones.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {path}")
    native = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(int(round(native / fps)), 1)
    idx = 0
    try:
        while cap.grab():
            if idx % step == 0:
                ok, frame = cap.retrieve()
                if ok:
                    if max_side:
                        frame = _resize(frame, max_side)  # shrink BEFORE colour conversion
                    yield idx / native, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            idx += 1
    finally:
        cap.release()
