"""Cut the best crops of each track out of a video and save them as JPEGs for inspection.

Run: python scripts/save_crops.py data/raw/test.mp4 artifacts/tracks/test_c0.35_s1280.json
     [--per-track 3] [--classes suitcase backpack]
"""
import argparse
from collections import Counter
from pathlib import Path

import cv2

from vidsearch.tracking.crops import extract_crops, select_crops
from vidsearch.tracking.tracker import load_tracks
from vidsearch.utils.config import ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("tracks", help="tracks JSON written by track_video.py")
    ap.add_argument("--per-track", type=int, default=3)
    ap.add_argument("--classes", nargs="*", help="only these classes, e.g. suitcase backpack")
    args = ap.parse_args()

    tracks = load_tracks(args.tracks)
    if args.classes:
        tracks = [t for t in tracks if t.cls in args.classes]
    refs = select_crops(tracks, per_track=args.per_track)
    crops = extract_crops(args.video, refs)

    out = ROOT / "experiments" / "results" / "crops" / Path(args.video).stem
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.jpg"):      # so reruns don't mix old and new crops
        old.unlink()

    saved = []
    for r, crop in zip(refs, crops):
        if crop is None:
            continue
        name = f"{r.cls.replace(' ', '_')}_{r.track_id:03d}_{r.t:05.1f}s.jpg"
        cv2.imwrite(str(out / name), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
        saved.append(r.cls)

    print(f"{len(tracks)} tracks -> {len(saved)} crops saved to {out}")
    print("crops per class:", dict(Counter(saved).most_common()))


if __name__ == "__main__":
    main()