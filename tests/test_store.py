import numpy as np

from vidsearch.indexing.store import FrameIndex


def unit(n, d=16, seed=0):
    x = np.random.default_rng(seed).normal(size=(n, d)).astype("float32")
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_search_returns_video_and_time():
    emb = unit(5)
    idx = FrameIndex(16)
    idx.add(emb, "a.mp4", [0, 1, 2, 3, 4])
    hit = idx.search(emb[3], k=1)[0]
    assert (hit["video"], hit["t"]) == ("a.mp4", 3.0)


def test_extra_metadata_survives_save_and_load(tmp_path):
    emb = unit(3)
    idx = FrameIndex(16)
    idx.add(emb, "a.mp4", [0.0, 1.0, 2.0],
            extra=[{"track_id": 7, "cls": "suitcase"}, {"track_id": 7, "cls": "suitcase"},
                   {"track_id": 9, "cls": "person"}])
    idx.save(tmp_path)
    hit = FrameIndex.load(tmp_path).search(emb[2], k=1)[0]
    assert (hit["track_id"], hit["cls"], hit["t"]) == (9, "person", 2.0)


def test_extra_is_optional():
    idx = FrameIndex(16)
    idx.add(unit(2), "a.mp4", [0, 1])
    assert "track_id" not in idx.meta[0]