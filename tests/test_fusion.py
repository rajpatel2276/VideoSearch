import numpy as np

from vidsearch.eval.stats import paired_bootstrap_ci, rank_of
from vidsearch.retrieval.fusion import FEATURES, _loss_and_grad, build_features, fit_fusion


def unit(rng, n, d=8):
    x = rng.normal(size=(n, d)).astype("float32")
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_build_features_matches_naive_loops():
    rng = np.random.default_rng(0)
    Q, F, E = unit(rng, 4), unit(rng, 9), unit(rng, 5)
    frame_video = ["a"] * 4 + ["b"] * 2 + ["c"] * 3
    crop_video = ["a", "a", "c", "c", "zzz"]                 # "zzz" is not an indexed video
    crop_cls = ["person", "cup", "person", "person", "car"]
    X, names, raw = build_features(Q, F, frame_video, E, crop_video, crop_cls)
    assert names == ["a", "b", "c"] and X.shape == (4, 3, len(FEATURES))
    fi = {f: i for i, f in enumerate(FEATURES)}

    for q in range(4):
        for vi, name in enumerate(names):
            s = np.sort([float(Q[q] @ F[i]) for i, v in enumerate(frame_video) if v == name])
            assert np.isclose(X[q, vi, fi["f_max"]], s[-1], atol=1e-5)
            assert np.isclose(X[q, vi, fi["f_mean"]], s.mean(), atol=1e-5)
            assert np.isclose(X[q, vi, fi["f_top3"]], s[-3:].mean(), atol=1e-5)
    # video "a": one person crop (#0) and one cup crop (#1)
    assert np.isclose(X[0, 0, fi["c_person"]], float(Q[0] @ E[0]), atol=1e-5)
    assert np.isclose(X[0, 0, fi["c_obj"]], float(Q[0] @ E[1]), atol=1e-5)
    # video "b" has no crops: filled with 0, flagged, and raw keeps -1
    assert X[0, 1, fi["c_obj"]] == 0 and X[0, 1, fi["has_obj"]] == 0 and raw["c_obj"][0, 1] == -1
    # video "c": two person crops, no object crop
    assert X[0, 2, fi["has_person"]] == 1 and X[0, 2, fi["has_obj"]] == 0
    assert np.isclose(X[0, 2, fi["log_n_crops"]], np.log1p(2))


def test_gradient_matches_finite_differences():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(6, 7, 3))
    gt = rng.integers(0, 7, size=6)
    w = rng.normal(size=3)
    _, g = _loss_and_grad(X, gt, w, l2=0.01)
    for k in range(3):
        d = np.zeros(3)
        d[k] = 1e-6
        lp, _ = _loss_and_grad(X, gt, w + d, 0.01)
        lm, _ = _loss_and_grad(X, gt, w - d, 0.01)
        assert np.isclose(g[k], (lp - lm) / 2e-6, atol=1e-5)


def test_fit_learns_to_trust_the_informative_feature():
    rng = np.random.default_rng(2)
    nq, nv = 300, 40
    gt = rng.integers(0, nv, size=nq)
    X = rng.normal(size=(nq, nv, 2)).astype("float32")
    X[np.arange(nq), gt, 0] += 2.0                      # feature 0 carries the answer, feature 1 is noise
    model = fit_fusion(X, gt, steps=300)
    assert abs(model.w[0]) > 5 * abs(model.w[1])
    assert np.mean(rank_of(model.score(X), gt) == 1) > np.mean(rank_of(X[:, :, 1], gt) == 1) + 0.3


def test_rank_of_and_bootstrap():
    S = np.array([[0.1, 0.9, 0.5], [0.3, 0.2, 0.1]])
    assert rank_of(S, np.array([2, 1])).tolist() == [2, 2]
    a = np.array([1, 0, 1, 0] * 50)
    assert paired_bootstrap_ci(a, a) == (0.0, 0.0, 0.0)
    mean, lo, hi = paired_bootstrap_ci(a, a + 0.5)
    assert mean == lo == hi == 0.5
    mean, lo, hi = paired_bootstrap_ci(np.zeros(200), (np.arange(200) % 2 == 0).astype(float))
    assert lo > 0.35 and hi < 0.65                       # true difference 0.5 -> interval around it