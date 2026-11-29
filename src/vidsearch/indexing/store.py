"""FAISS exact inner-product index over frame embeddings + (video, timestamp) metadata."""
from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np


class FrameIndex:
    def __init__(self, dim: int):
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)  # embeddings are normalised -> IP == cosine
        self.meta: list[dict] = []

    def __len__(self) -> int:
        return self.index.ntotal

    def add(self, emb: np.ndarray, video: str, timestamps, extra: list[dict] | None = None) -> None:
        emb = np.ascontiguousarray(emb, dtype=np.float32)
        self.index.add(emb)
        for i, t in enumerate(timestamps):
            m = {"video": video, "t": float(t)}
            if extra:
                m.update(extra[i])          # e.g. {"track_id": 5, "cls": "suitcase"}
            self.meta.append(m)

    def search(self, query: np.ndarray, k: int = 20) -> list[dict]:
        q = np.ascontiguousarray(query.reshape(1, -1), dtype=np.float32)
        scores, ids = self.index.search(q, min(k, len(self)))
        return [{**self.meta[i], "score": float(s)} for s, i in zip(scores[0], ids[0]) if i >= 0]

    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(d / "frames.faiss"))
        (d / "meta.json").write_text(json.dumps(self.meta))

    @classmethod
    def load(cls, directory: str | Path) -> "FrameIndex":
        d = Path(directory)
        index = faiss.read_index(str(d / "frames.faiss"))
        obj = cls(index.d)
        obj.index = index
        obj.meta = json.loads((d / "meta.json").read_text())
        return obj