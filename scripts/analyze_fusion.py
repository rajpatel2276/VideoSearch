"""Why did fusing crops with frames change the MSR-VTT results? A query-by-query diagnosis.

Run: python scripts/analyze_fusion.py [--name msrvtt] [--entities msrvtt_entities] [--pool top3]
"""
import argparse
import json
import re
from collections import Counter

import numpy as np

from eval_msrvtt import video_scores  # same scoring code as the evaluation (scripts/ is on sys.path)
from vidsearch.embedding.siglip import SigLIPEmbedder
from vidsearch.indexing.store import FrameIndex
from vidsearch.utils.config import ROOT, load_config
from vidsearch.utils.device import get_device

PERSON_WORDS = {"man", "men", "woman", "women", "boy", "boys", "girl", "girls", "people", "person",
                "child", "children", "kid", "kids", "lady", "ladies", "guy", "guys", "someone",
                "player", "players", "he", "she"}


def entity_best(Q, E, crop_video, crop_cls, names):
    """Best crop per (query, video): its score and its class ("" = the video has no crops)."""
    col = {n: i for i, n in enumerate(names)}
    sims = Q @ E.T
    score = np.full((Q.shape[0], len(names)), -1.0, dtype=sims.dtype)
    cls = np.full((Q.shape[0], len(names)), "", dtype=object)
    by_video: dict[str, list[int]] = {}
    for j, v in enumerate(crop_video):
        if v in col:
            by_video.setdefault(v, []).append(j)
    crop_cls = np.array(crop_cls, dtype=object)
    for v, js in by_video.items():
        js = np.array(js)
        local = sims[:, js]
        best = local.argmax(axis=1)
        score[:, col[v]] = local[np.arange(len(Q)), best]
        cls[:, col[v]] = crop_cls[js][best]
    return score, cls


def rank_of(S, gt):
    """Rank of the correct video for every query (1 = first)."""
    return 1 + (S > S[np.arange(len(gt)), gt][:, None]).sum(axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="msrvtt")
    ap.add_argument("--entities", default="msrvtt_entities")
    ap.add_argument("--pool", default="top3")
    args = ap.parse_args()

    cfg = load_config()
    idx_dir = ROOT / cfg["paths"]["indexes"]
    queries = json.loads((ROOT / "data/benchmarks/msrvtt/test_1k.json").read_text())
    f_index, e_index = FrameIndex.load(idx_dir / args.name), FrameIndex.load(idx_dir / args.entities)
    F = f_index.index.reconstruct_n(0, len(f_index))
    E = e_index.index.reconstruct_n(0, len(e_index))

    emb = SigLIPEmbedder(cfg["embedding"]["model"], get_device(cfg["device"]["use_cuda"]),
                         cfg["device"]["fp16"])
    caps = [q["caption"] for q in queries]
    Q = np.concatenate([emb.embed_text(caps[i:i + 64]) for i in range(0, len(caps), 64)])

    frame_s, names = video_scores(Q, F, [m["video"] for m in f_index.meta], args.pool)
    ent_s, ent_c = entity_best(Q, E, [m["video"] for m in e_index.meta],
                               [m["cls"] for m in e_index.meta], names)
    col = {n: i for i, n in enumerate(names)}
    keep = [i for i, q in enumerate(queries) if q["video"] in col]
    gt = np.array([col[queries[i]["video"]] for i in keep])
    FS, ES, EC = frame_s[keep], ent_s[keep], ent_c[keep]
    FU = np.maximum(FS, ES)
    n = len(keep)
    rf, ru = rank_of(FS, gt), rank_of(FU, gt)
    top_u = FU.argmax(axis=1)

    gained = np.where((rf > 1) & (ru == 1))[0]
    lost = np.where((rf == 1) & (ru > 1))[0]
    print(f"{n} queries | R@1 frames {np.mean(rf == 1):.3f} -> fused {np.mean(ru == 1):.3f}")
    print("\n[1] Who moved? (by whether the correct video is ranked FIRST)")
    print(f"    wrong -> right (gained): {len(gained)}")
    print(f"    right -> wrong (lost)  : {len(lost)}")
    print(f"    rank got better / worse / same (any position): "
          f"{int((ru < rf).sum())} / {int((ru > rf).sum())} / {int((ru == rf).sum())}")
    crop_top = ES[np.arange(n), top_u] > FS[np.arange(n), top_u]
    print(f"    fused top-1 came from a crop for {crop_top.mean():.1%} of ALL queries")
    if len(lost):
        w = top_u[lost]
        print(f"    of the {len(lost)} lost queries, the winner was crop-driven in "
              f"{(ES[lost, w] > FS[lost, w]).mean():.0%}  (should be ~100% by construction)")

    # which crop classes did the winning?
    index_cls = Counter(m["cls"] for m in e_index.meta)
    lost_cls = Counter(EC[q, top_u[q]] for q in lost)
    gained_cls = Counter(EC[q, gt[q]] for q in gained)
    print("\n[2] Class of the crop that decided the query")
    print(f"    {'class':14s} {'lost':>6s} {'gained':>7s} {'share of all crops':>20s}")
    top = [c for c, _ in (lost_cls + gained_cls).most_common(8)]
    for c in top:
        print(f"    {c:14s} {lost_cls[c]:6d} {gained_cls[c]:7d} {index_cls[c] / len(e_index):19.1%}")

    # does the caption talk about something a detector can find?
    classes = set(index_cls)
    obj_words = {c for c in classes if c != "person" and " " not in c}
    obj_phrases = [c for c in classes if " " in c]

    def mentions_object(cap):
        low = cap.lower()
        toks = re.findall(r"[a-z]+", low)
        return any(t in obj_words or t.rstrip("s") in obj_words for t in toks) or \
            any(p in low for p in obj_phrases)

    def mentions_person(cap):
        return any(t in PERSON_WORDS for t in re.findall(r"[a-z]+", cap.lower()))

    kc = [caps[i] for i in keep]
    obj = np.array([mentions_object(c) for c in kc])
    per = np.array([mentions_person(c) for c in kc])
    groups = {"names a non-person object": obj, "mentions a person": per,
              "neither": ~obj & ~per, "all queries": np.ones(n, bool)}
    print("\n[3] Does the caption name something a detector can find? (crude keyword match)")
    print(f"    {'caption group':28s} {'n':>5s} {'R@1 frames':>11s} {'R@1 fused':>10s} {'change':>8s}")
    table = {}
    for g, mask in groups.items():
        if mask.sum() == 0:
            continue
        a, b = float(np.mean(rf[mask] == 1)), float(np.mean(ru[mask] == 1))
        table[g] = {"n": int(mask.sum()), "r1_frames": a, "r1_fused": b}
        print(f"    {g:28s} {int(mask.sum()):5d} {a:11.3f} {b:10.3f} {100 * (b - a):+7.1f}")

    out = ROOT / "experiments" / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / "fusion_analysis.json").write_text(json.dumps({
        "n": n, "gained": len(gained), "lost": len(lost), "groups": table,
        "lost_classes": dict(lost_cls), "gained_classes": dict(gained_cls)}, indent=2))
    print("\n[4] A few queries that got WORSE (caption / winning crop class / winning video):")
    for q in lost[:6]:
        print(f'    "{kc[q][:60]}"  <- {EC[q, top_u[q]]!r} crop in {names[top_u[q]]} (want {names[gt[q]]})')


if __name__ == "__main__":
    main()