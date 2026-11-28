"""Merge nearby frame hits into time segments (a first step towards Week 7 grounding)."""
from __future__ import annotations


def merge_hits(hits: list[dict], gap: float = 2.0) -> list[dict]:
    """Group hits by video; merge those within `gap` seconds into one segment.

    Returns segments sorted by best score: {video, start, end, score, n_frames}.
    """
    by_video: dict[str, list[dict]] = {}
    for h in hits:
        by_video.setdefault(h["video"], []).append(h)

    segments = []
    for video, hs in by_video.items():
        hs.sort(key=lambda h: h["t"])
        cur = {"video": video, "start": hs[0]["t"], "end": hs[0]["t"],
               "score": hs[0]["score"], "n_frames": 1}
        for h in hs[1:]:
            if h["t"] - cur["end"] <= gap:
                cur["end"] = h["t"]
                cur["score"] = max(cur["score"], h["score"])
                cur["n_frames"] += 1
            else:
                segments.append(cur)
                cur = {"video": video, "start": h["t"], "end": h["t"],
                       "score": h["score"], "n_frames": 1}
        segments.append(cur)
    return sorted(segments, key=lambda s: -s["score"])
