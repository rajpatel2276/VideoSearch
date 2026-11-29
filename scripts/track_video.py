"""Detect + track objects in one video and save the tracks.

Run: python scripts/track_video.py data/raw/test.mp4 [--fps 5] [--conf 0.35] [--annotate]
"""
import argparse
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2

from vidsearch.sampling.uniform import video_info
from vidsearch.tracking.tracker import save_tracks, track_video
from vidsearch.utils.config import ROOT, load_config


def write_annotation(video, tracks, fps, out_path, max_side=720):
    """Re-read the video at the tracking rate and draw each track's box + label."""
    by_t = defaultdict(list)
    for tr in tracks:
        for t, b in zip(tr.times, tr.boxes):
            by_t[t].append((tr.track_id, tr.cls, b))

    cap = cv2.VideoCapture(str(video))
    native = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stride = max(int(round(native / fps)), 1)
    writer, i = None, 0
    while cap.grab():
        if i % stride == 0:
            ok, frame = cap.retrieve()
            if ok:
                h, w = frame.shape[:2]
                s = min(1.0, max_side / max(h, w))
                frame = cv2.resize(frame, (round(w * s), round(h * s)))
                for tid, cls, (x1, y1, x2, y2) in by_t.get(round(i / native, 3), []):
                    p1, p2 = (int(x1 * s), int(y1 * s)), (int(x2 * s), int(y2 * s))
                    cv2.rectangle(frame, p1, p2, (0, 255, 0), 2)
                    cv2.putText(frame, f"{cls}#{tid}", (p1[0], max(p1[1] - 4, 12)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
                if writer is None:
                    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                             fps, (frame.shape[1], frame.shape[0]))
                writer.write(frame)
        i += 1
    cap.release()
    if writer:
        writer.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--fps", type=float, default=None, help="tracking rate (default: config)")
    ap.add_argument("--conf", type=float, default=None)
    ap.add_argument("--imgsz", type=int, default=None, help="detector input size (default: config)")
    ap.add_argument("--annotate", action="store_true", help="save a video with boxes drawn")
    args = ap.parse_args()

    cfg = load_config()
    det = cfg["detector"]
    fps = args.fps or det["fps"]
    conf = args.conf or det["conf"]
    imgsz = args.imgsz or det["imgsz"]
    tag = f"{Path(args.video).stem}_c{conf}_s{imgsz}"   # so runs don't overwrite each other

    from ultralytics import YOLO  # imported here so the helpers above stay importable without it

    model = YOLO(det["weights"])
    t0 = time.perf_counter()
    tracks = track_video(args.video, model, fps=fps, conf=conf, imgsz=imgsz,
                         tracker=det["tracker"])
    dt = time.perf_counter() - t0

    dur = video_info(args.video)["duration"]
    print(f"\n{len(tracks)} tracks in {dur:.1f}s of video "
          f"(tracked at {fps} fps, {dt:.1f}s of compute)")
    print("tracks per class:", dict(Counter(t.cls for t in tracks).most_common()))
    print("\nlongest tracks:")
    for t in sorted(tracks, key=lambda t: len(t.times), reverse=True)[:8]:
        print(f"  {t.cls:12s} #{t.track_id:<4d} {t.start:5.1f}s - {t.end:5.1f}s  "
              f"{len(t.times):3d} detections  mean conf {sum(t.confs) / len(t.confs):.2f}")

    others = [t for t in tracks if t.cls != "person"]
    print(f"\nnon-person tracks ({len(others)}):")
    for t in others:
        print(f"  {t.cls:12s} #{t.track_id:<4d} {t.start:5.1f}s - {t.end:5.1f}s  "
              f"{len(t.times):3d} detections  mean conf {sum(t.confs) / len(t.confs):.2f}")
    out = ROOT / cfg["paths"]["tracks"] / f"{tag}.json"
    save_tracks(tracks, out)
    print(f"\nsaved tracks -> {out}")

    if args.annotate:
        vid_out = ROOT / "experiments" / "results" / f"{tag}_tracks.mp4"
        write_annotation(args.video, tracks, fps, vid_out)
        print(f"saved annotated video -> {vid_out}")


if __name__ == "__main__":
    main()