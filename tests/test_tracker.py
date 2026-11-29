from types import SimpleNamespace

import numpy as np

from vidsearch.tracking.tracker import load_tracks, save_tracks, tracks_from_results


def fake(ids, xyxy, cls, conf):
    boxes = SimpleNamespace(
        id=None if ids is None else np.array(ids, float),
        xyxy=np.array(xyxy, float).reshape(-1, 4),
        cls=np.array(cls, float),
        conf=np.array(conf, float),
    )
    return SimpleNamespace(boxes=boxes)


NAMES = {0: "person", 28: "suitcase"}


def test_groups_detections_into_tracks():
    results = [
        fake([1, 2], [[0, 0, 10, 10], [20, 20, 30, 30]], [0, 28], [0.9, 0.5]),
        fake(None, [], [], []),                       # a frame with no tracked objects
        fake([1], [[1, 1, 11, 11]], [0], [0.8]),
    ]
    tracks = tracks_from_results(results, native_fps=10.0, stride=5, names=NAMES)
    assert [t.track_id for t in tracks] == [1, 2]
    person, case = tracks
    assert person.cls == "person" and person.times == [0.0, 1.0]  # result 2 -> frame 10 -> 1.0 s
    assert case.cls == "suitcase" and len(case.times) == 1
    assert (person.start, person.end) == (0.0, 1.0)


def test_label_is_majority_vote():
    results = [
        fake([7], [[0, 0, 5, 5]], [0], [0.9]),
        fake([7], [[0, 0, 5, 5]], [28], [0.4]),       # one-off misclassification
        fake([7], [[0, 0, 5, 5]], [0], [0.9]),
    ]
    (t,) = tracks_from_results(results, 10.0, 1, NAMES)
    assert t.cls == "person"


def test_save_load_roundtrip(tmp_path):
    results = [fake([1], [[0, 0, 10, 10]], [0], [0.9])]
    tracks = tracks_from_results(results, 10.0, 1, NAMES)
    save_tracks(tracks, tmp_path / "t.json")
    assert load_tracks(tmp_path / "t.json") == tracks