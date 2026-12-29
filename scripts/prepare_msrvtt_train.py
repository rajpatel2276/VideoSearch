"""Prepare the MSR-VTT 9k training split: captions + videos, checked to be disjoint from the test set.

Run: python scripts/prepare_msrvtt_train.py
"""
import json
import shutil
import statistics
import zipfile
from collections import Counter
from pathlib import Path

from huggingface_hub import hf_hub_download

from vidsearch.utils.config import ROOT

REPO = "friedrichor/MSR-VTT"
base = ROOT / "data" / "benchmarks" / "msrvtt"


def flatten_pairs(entries):
    """Turn the metadata into (video file, caption) pairs, whether an entry holds one caption
    or a list of captions."""
    pairs = []
    for e in entries:
        video = e.get("video") or f"{e['video_id']}.mp4"
        caps = e["caption"]
        for c in ([caps] if isinstance(caps, str) else caps):
            if c and c.strip():
                pairs.append((video, c.strip()))
    return pairs


def main():
    base.mkdir(parents=True, exist_ok=True)

    # 1. metadata, and a look at what shape it really has
    meta_path = hf_hub_download(REPO, "msrvtt_train_9k.json", repo_type="dataset", local_dir=base)
    entries = json.loads(Path(meta_path).read_text())
    if not isinstance(entries, list):
        raise SystemExit(f"Expected a list of entries, got {type(entries).__name__}")
    first = entries[0]
    print(f"{len(entries)} entries; keys of the first: {sorted(first)}")
    print(f"'caption' is a {type(first['caption']).__name__} in the first entry")

    pairs = flatten_pairs(entries)
    videos = sorted({v for v, _ in pairs})
    per_video = Counter(v for v, _ in pairs)
    print(f"{len(pairs)} (video, caption) pairs over {len(videos)} videos; captions per video: "
          f"min {min(per_video.values())}, median {statistics.median(per_video.values()):.0f}, "
          f"max {max(per_video.values())}")
    for v, c in pairs[:3]:
        print(f'  e.g. {v}: "{c}"')

    # 2. the training videos must not overlap the test videos, or every result would be inflated
    test_file = base / "test_1k.json"
    if not test_file.exists():
        raise SystemExit("test_1k.json not found: run scripts/prepare_msrvtt.py first")
    test_videos = {q["video"] for q in json.loads(test_file.read_text())}
    overlap = test_videos & set(videos)
    print(f"overlap between train and test videos: {len(overlap)}")
    if overlap:
        raise SystemExit("STOP: training and test sets overlap. Results would be invalid.")

    # 3. extract the training videos from the archive we already downloaded
    zip_path = base / "MSRVTT_Videos.zip"
    if not zip_path.exists():
        zip_path = Path(hf_hub_download(REPO, "MSRVTT_Videos.zip", repo_type="dataset", local_dir=base))
    out_dir = base / "train_videos"
    out_dir.mkdir(exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        members = {Path(n).name: n for n in z.namelist() if n.lower().endswith(".mp4")}
        missing = []
        for name in videos:
            if name not in members:
                missing.append(name)
                continue
            target = out_dir / name
            if not target.exists():
                with z.open(members[name]) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    print(f"extracted {len(videos) - len(missing)} videos to {out_dir}; missing: {len(missing)} {missing[:5]}")

    # 4. save the training pairs (only for videos we actually have)
    gone = set(missing)
    kept = [{"video": v, "caption": c} for v, c in pairs if v not in gone]
    (base / "train_pairs.json").write_text(json.dumps(kept))
    print(f"wrote {len(kept)} training pairs -> {base / 'train_pairs.json'}")


if __name__ == "__main__":
    main()