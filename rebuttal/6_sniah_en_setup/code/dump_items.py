#!/usr/bin/env python3
"""Dump S-NIAH items (jsonl) for score_items.py.

Two sizing modes per length L (both seed-0 RNG per (task, cell), depth_i = (i+0.5)/n):
  haystack L : haystack body = L characters (paper 0.5k/1k/2k cells; total prompt is ~310+ B longer)
  fit L      : largest haystack s.t. BOS + prompt + answer <= L bytes (paper 4k cell; binary search
               from a saved RNG state -- make_sample draws the same number of values for any size)

Paper set = --haystack 512 1024 2048 --fit 4096, n=250 (3 tasks x 4 cells x 250 = 3,000 items):
  python dump_items.py --haystack 512 1024 2048 --fit 4096 --out items.jsonl

The "fit" cell RNG is one stream per task across items (as dump_sniah_fit_pairs.py); the "haystack"
cells restart seed 0 per (task, length) (as dump_sniah_pairs.py). Both are kept for byte-identity.
"""
import argparse, json, random, sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sniah_data import make_sample, TASKS  # noqa: E402


def scored_bytes(s):
    return 1 + len((s["prompt"] + s["answer"]).encode())     # +1 BOS


def item(task, label, s, **extra):
    return {"type": "gen", "probe": f"sniah{task}", "task": f"sniah{task}", "cond": f"sniah{task}/{label}",
            "length": label, "key": s["key"], "depth": s["depth"], "prompt": s["prompt"],
            "value": s["value"], "answer": s["answer"], "scored_bytes_with_bos": scored_bytes(s), **extra}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["1", "2", "3"])
    ap.add_argument("--n", type=int, default=250)
    ap.add_argument("--haystack", nargs="*", type=int, default=[])
    ap.add_argument("--fit", nargs="*", type=int, default=[])
    ap.add_argument("--max_bytes", type=int, default=4096, help="assert every item fits (BLT truncates silently)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    recs = []
    for task in a.tasks:
        ht, vt = TASKS[task]
        for L in a.haystack:
            rng = random.Random(a.seed)
            for i in range(a.n):
                recs.append(item(task, L, make_sample(L, (i + 0.5) / a.n, rng, ht, vt), haystack_chars=L))
        for B in a.fit:
            rng = random.Random(a.seed)
            for i in range(a.n):
                depth, state = (i + 0.5) / a.n, rng.getstate()

                def build(tc):
                    rng.setstate(state)
                    return make_sample(tc, depth, rng, ht, vt)
                lo, hi = 64, B
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    if scored_bytes(build(mid)) <= B:
                        lo = mid
                    else:
                        hi = mid - 1
                s = build(lo)
                assert scored_bytes(s) <= B, (task, B, i)
                recs.append(item(task, B, s, haystack_chars=lo, budget_bytes=B))

    over = [r["cond"] for r in recs if r["scored_bytes_with_bos"] > a.max_bytes]
    if over:
        print(f"WARNING: {len(over)} items > {a.max_bytes} B (BLT would left-truncate): "
              f"{sorted(set(over))}", file=sys.stderr)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    st = defaultdict(list)
    for r in recs:
        st[r["cond"]].append(r["scored_bytes_with_bos"])
    print(f"wrote {len(recs)} -> {a.out}")
    for c, v in st.items():
        print(f"  {c:14s} n={len(v)}  scored+BOS bytes {min(v)}-{max(v)}")


if __name__ == "__main__":
    main()
