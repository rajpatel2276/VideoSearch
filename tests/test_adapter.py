import math

import numpy as np
import torch

from vidsearch.retrieval.adapter import (TextAdapter, build_caption_table, info_nce, sample_batch,
                                          train_adapter)


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def test_untrained_adapter_is_the_identity():
    q = unit(np.random.default_rng(0).normal(size=(5, 16))).astype("float32")
    assert np.allclose(TextAdapter(16, 32).adapt(q), q, atol=1e-6)


def test_info_nce_low_when_aligned_and_log_b_when_uninformative():
    eye = torch.eye(8)
    assert float(info_nce(eye, eye, torch.tensor(math.log(100.0)))) < 0.01
    rnd = torch.nn.functional.normalize(torch.randn(8, 8), dim=-1)
    assert abs(float(info_nce(eye, rnd, torch.tensor(math.log(1e-6)))) - math.log(8)) < 1e-3


def test_caption_table_and_batch_sampling():
    pair_video = np.array([0, 0, 1, 2, 2, 2])
    table, counts = build_caption_table(pair_video, 3)
    assert counts.tolist() == [2, 1, 3]
    assert table.tolist() == [[0, 1, -1], [2, -1, -1], [3, 4, 5]]

    starts, fcounts = np.array([0, 4, 5]), np.array([4, 1, 6])
    rng = np.random.default_rng(0)
    for _ in range(50):
        vids, cap, fidx = sample_batch(rng, np.arange(3), starts, fcounts, table, counts, 3, 4)
        assert sorted(vids) == [0, 1, 2]                       # distinct videos
        assert (pair_video[cap] == vids).all()                 # each caption belongs to its video
        assert ((fidx >= starts[vids][:, None]) & (fidx < (starts + fcounts)[vids][:, None])).all()


def _synthetic_task(seed=0, n_videos=300, dim=16, frames_per=5, caps_per=4):
    """Captions live in a ROTATED copy of the video space, so plain dot-product retrieval is poor
    but a learned map can fix it."""
    rng = np.random.default_rng(seed)
    base = unit(rng.normal(size=(n_videos, dim)))
    rot, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    frames = unit(base[:, None, :] + 0.15 * rng.normal(size=(n_videos, frames_per, dim)))
    caps = unit((base @ rot)[:, None, :] + 0.15 * rng.normal(size=(n_videos, caps_per, dim)))
    return (frames.reshape(-1, dim).astype("float32"), caps.reshape(-1, dim).astype("float32"),
            np.repeat(np.arange(n_videos), caps_per), frames_per)


def _val_fn_factory(frames, caps, pair_video, frames_per, val_videos):
    """R@1 of caption -> video over the held-out videos (mean-pooled frames)."""
    vid_vecs = unit(frames.reshape(-1, frames_per, frames.shape[1]).mean(1))[val_videos]
    rows = np.where(np.isin(pair_video, val_videos))[0]
    gt = np.searchsorted(val_videos, pair_video[rows])

    def val_fn(adapter):
        s = adapter.adapt(caps[rows]) @ vid_vecs.T
        return float(np.mean(s.argmax(1) == gt))
    return val_fn


def test_training_recovers_a_hidden_rotation_on_unseen_videos():
    frames, caps, pair_video, fp = _synthetic_task()
    n_videos = 300
    val_videos = np.arange(240, 300)                       # never trained on
    train_videos = np.arange(0, 240)
    table, counts = build_caption_table(pair_video, n_videos)
    val_fn = _val_fn_factory(frames, caps, pair_video, fp, val_videos)
    adapter, hist = train_adapter(
        torch.from_numpy(caps), torch.from_numpy(frames),
        np.arange(n_videos) * fp, np.full(n_videos, fp), table, counts, train_videos, val_fn,
        steps=600, batch=64, k_frames=3, lr=3e-3, hidden=64, eval_every=100, log=lambda *_: None)
    zero_shot, trained = hist[0][2], val_fn(adapter)
    assert zero_shot < 0.5                                 # rotated space: plain matching is poor
    assert trained > zero_shot + 0.3                       # and the adapter fixes much of it, on unseen videos


def test_returned_adapter_is_never_worse_than_zero_shot_on_validation():
    rng = np.random.default_rng(1)
    n_videos, dim, fp = 120, 16, 4
    frames = unit(rng.normal(size=(n_videos * fp, dim))).astype("float32")
    caps = unit(rng.normal(size=(n_videos * 3, dim))).astype("float32")   # captions unrelated to videos
    pair_video = np.repeat(np.arange(n_videos), 3)
    table, counts = build_caption_table(pair_video, n_videos)
    val_videos = np.arange(90, 120)
    val_fn = _val_fn_factory(frames, caps, pair_video, fp, val_videos)
    adapter, hist = train_adapter(
        torch.from_numpy(caps), torch.from_numpy(frames),
        np.arange(n_videos) * fp, np.full(n_videos, fp), table, counts, np.arange(0, 90), val_fn,
        steps=100, batch=32, k_frames=2, hidden=32, eval_every=25, log=lambda *_: None)
    assert val_fn(adapter) >= hist[0][2] - 1e-9


def test_save_and_load_roundtrip(tmp_path):
    from vidsearch.retrieval.adapter import load_adapter, save_adapter
    a = TextAdapter(16, 24)
    with torch.no_grad():
        a.net[3].weight.normal_()                       # make it differ from the identity
    q = unit(np.random.default_rng(3).normal(size=(4, 16))).astype("float32")
    save_adapter(a, tmp_path / "a.pt")
    assert np.allclose(load_adapter(tmp_path / "a.pt").adapt(q), a.adapt(q), atol=1e-6)