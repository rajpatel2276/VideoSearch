import cv2
import numpy as np

from vidsearch.tracking.crops import CropRef, cap_per_class, extract_crops, select_crops
from vidsearch.tracking.tracker import Track


def test_select_prefers_big_confident_and_spreads_in_time():
    t = Track(
        1, "suitcase",
        times=[0.0, 0.2, 0.4, 1.0, 2.0],
        boxes=[[0, 0, 40, 40], [0, 0, 100, 100], [0, 0, 100, 100], [0, 0, 60, 60], [0, 0, 8, 8]],
        confs=[0.5, 0.6, 0.9, 0.5, 0.9],
    )
    refs = select_crops([t], per_track=2, min_conf=0.3, min_side=24, min_gap=0.4)
    # best is t=0.4; t=0.2 is too close in time; t=1.0 is next; t=2.0 is too small
    assert [r.t for r in refs] == [0.4, 1.0]


def test_select_skips_low_confidence():
    t = Track(1, "person", times=[0.0], boxes=[[0, 0, 100, 100]], confs=[0.1])
    assert select_crops([t], min_conf=0.3) == []


def test_cap_per_class_keeps_best_of_each_class():
    people = [CropRef(i, "person", float(i), [0, 0, 1, 1], score=float(i)) for i in range(5)]
    cases = [CropRef(10 + i, "suitcase", float(i), [0, 0, 1, 1], score=0.1) for i in range(2)]
    kept = cap_per_class(people + cases, n=3)
    assert sorted(r.track_id for r in kept if r.cls == "person") == [2, 3, 4]  # 3 highest scores
    assert sum(r.cls == "suitcase" for r in kept) == 2                          # objects untouched
    

def test_extract_crops_cuts_the_right_region(tmp_path):
    path = str(tmp_path / "v.mp4")
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 48))
    for _ in range(30):
        frame = np.full((48, 64, 3), 100, np.uint8)
        frame[10:30, 10:40] = (0, 0, 255)             # a red rectangle (BGR)
        w.write(frame)
    w.release()

    ref = CropRef(track_id=1, cls="x", t=0.5, box=[10, 10, 40, 30], score=1.0)
    (crop,) = extract_crops(path, [ref], pad=0.0)
    assert crop.shape[:2] == (20, 30)
    assert crop[..., 0].mean() > 200 and crop[..., 2].mean() < 60   # RGB: red, not blue