"""Query the index.  Usage: python scripts/search.py "a person riding a bicycle" --k 30"""
import argparse
import time

from vidsearch.embedding.siglip import SigLIPEmbedder
from vidsearch.indexing.store import FrameIndex
from vidsearch.retrieval.merge import merge_hits
from vidsearch.utils.config import ROOT, load_config
from vidsearch.utils.device import get_device


def fmt(t: float) -> str:
    return f"{int(t // 60):02d}:{t % 60:04.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--k", type=int, default=30, help="frame hits to retrieve")
    ap.add_argument("--top", type=int, default=5, help="segments to show")
    ap.add_argument("--name", default="baseline")
    ap.add_argument("--gap", type=float, default=2.0)
    args = ap.parse_args()

    cfg = load_config()
    device = get_device(cfg["device"]["use_cuda"])
    embedder = SigLIPEmbedder(cfg["embedding"]["model"], device, cfg["device"]["fp16"])
    index = FrameIndex.load(ROOT / cfg["paths"]["indexes"] / args.name)

    t0 = time.perf_counter()
    q = embedder.embed_text([args.query])[0]
    hits = index.search(q, args.k)
    segs = merge_hits(hits, args.gap)[: args.top]
    ms = (time.perf_counter() - t0) * 1000

    print(f'\nQuery: "{args.query}"   ({ms:.0f} ms, {len(index)} frames indexed)\n')
    for i, s in enumerate(segs, 1):
        print(f"{i}. {s['video']}  [{fmt(s['start'])} - {fmt(s['end'])}]  "
              f"score={s['score']:.3f}  frames={s['n_frames']}")


if __name__ == "__main__":
    main()
