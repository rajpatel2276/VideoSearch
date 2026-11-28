"""Download MSR-VTT metadata (small files only) and show their structure.

Run: python scripts/fetch_msrvtt_meta.py
"""
import csv
import json

from huggingface_hub import HfApi, hf_hub_download

from vidsearch.utils.config import ROOT

REPO = "friedrichor/MSR-VTT"
dest = ROOT / "data" / "benchmarks" / "msrvtt"   # git-ignored, so safe for big files
dest.mkdir(parents=True, exist_ok=True)

# 1. how big is the video archive? (so we can plan before downloading anything large)
info = HfApi().get_paths_info(REPO, ["MSRVTT_Videos.zip"], repo_type="dataset")
print(f"MSRVTT_Videos.zip size: {info[0].size / 1e9:.2f} GB\n")

# 2. download only the two small metadata files
for fname in ["msrvtt_test_1k.json", "raw_data/MSRVTT_JSFUSION_test.csv"]:
    path = hf_hub_download(REPO, fname, repo_type="dataset", local_dir=dest)
    print("saved:", path)

# 3. show what's inside
data = json.loads((dest / "msrvtt_test_1k.json").read_text())
print(f"\nmsrvtt_test_1k.json -> {type(data).__name__} with {len(data)} entries")
first = data[0] if isinstance(data, list) else next(iter(data.items()))
print(json.dumps(first, indent=2)[:800])

with open(dest / "raw_data" / "MSRVTT_JSFUSION_test.csv", newline="") as f:
    rows = list(csv.reader(f))
print(f"\nMSRVTT_JSFUSION_test.csv -> {len(rows) - 1} rows")
print("header:", rows[0])
print("first row:", rows[1])