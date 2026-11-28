"""Download MSR-VTT videos and extract only the 1k-A test split.

Run: python scripts/prepare_msrvtt.py
"""
import csv
import json
import shutil
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download

from vidsearch.utils.config import ROOT

REPO = "friedrichor/MSR-VTT"
base = ROOT / "data" / "benchmarks" / "msrvtt"
video_dir = base / "videos"
video_dir.mkdir(parents=True, exist_ok=True)

# 1. the standard 1k-A test split: one caption per video
with open(base / "raw_data" / "MSRVTT_JSFUSION_test.csv", newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
queries = [{"video": r["video_id"] + ".mp4", "caption": r["sentence"]} for r in rows]
wanted = {q["video"] for q in queries}
print(f"{len(queries)} queries over {len(wanted)} unique videos")

# 2. cross-check against the other metadata file
meta = json.loads((base / "msrvtt_test_1k.json").read_text())
json_ids = {m["video"] for m in meta}
print(f"msrvtt_test_1k.json: {len(json_ids)} videos, overlap with CSV: {len(json_ids & wanted)}")

# 3. download the archive (2.19 GB; resumes if interrupted)
zip_path = hf_hub_download(REPO, "MSRVTT_Videos.zip", repo_type="dataset", local_dir=base)
print("zip:", zip_path)

# 4. extract only the wanted videos, flattened into videos/
with zipfile.ZipFile(zip_path) as z:
    members = {Path(n).name: n for n in z.namelist() if n.lower().endswith(".mp4")}
    print(f"archive has {len(members)} mp4 files, e.g. {list(members.values())[:3]}")
    missing = []
    for name in sorted(wanted):
        if name not in members:
            missing.append(name)
            continue
        target = video_dir / name
        if not target.exists():
            with z.open(members[name]) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)

print(f"extracted: {len(wanted) - len(missing)}, missing: {len(missing)} {missing[:5]}")

# 5. save the evaluation queries (only for videos we actually have)
kept = [q for q in queries if q["video"] not in set(missing)]
(base / "test_1k.json").write_text(json.dumps(kept, indent=1))
print(f"wrote {len(kept)} queries -> {base / 'test_1k.json'}")