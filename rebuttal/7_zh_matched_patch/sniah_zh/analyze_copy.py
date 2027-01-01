#!/usr/bin/env python3
"""Repeated-string copy probe analysis (<run>/sniah_zh_probe/<step>/copy.jsonl from gen_copy_items.py items).
The first unit of the second copy is unpredictable (no cue), so everything is measured on units 1.. of the copy:
  acc   : % of units whose argmax is the gold unit (bytes for byte models, Llama-3 tokens for the Transformer)
  exact : % of items with every unit 1.. correct (verbatim copy after the first unit)
  bpb   : bits per byte on units 1.. (sum -log p / ln 2 / bytes) -- comparable across byte and token models
Fixed-pattern models also split by phase: does the second copy start at the same phase of the boundary cycle as the first
(identical patches over the string) or not?
  ZH_RUNS=<dir with the run directories> python analyze_copy.py
"""
import json, glob, math, os, sys, collections, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from zh_models import RUNS as D, MODELS as _MODELS  # noqa: E402
MODELS = [(lab, run, cyc) for lab, run, _, cyc in _MODELS]
CONDS = ["0", "256", "1024", "4096", "unseen"]


def stats(rows):
    acc = np.mean([np.mean(r["greedy"][1:]) for r in rows])
    exact = np.mean([all(r["greedy"][1:]) for r in rows])
    nb = sum(len("".join(r["units"][1:]).encode()) for r in rows)
    bpb = -sum(sum(r["logp"][1:]) for r in rows) / math.log(2) / nb
    return 100 * acc, 100 * exact, bpb


out = {}
for lab, run, cyc in MODELS:
    f = glob.glob(f"{D}/{run}/sniah_zh_probe/*/copy.jsonl")
    if not f: continue
    R = [json.loads(l) for l in open(f[0])]
    by = collections.defaultdict(list)
    for r in R: by[(r["task"].split("_")[1], r["cond"].split("/")[1])].append(r)
    out[lab] = {k: stats(v) for k, v in by.items()}
    if cyc:
        ph = collections.defaultdict(list)
        for r in R:
            if r["off_first"] < 0: continue
            ph[(r["task"].split("_")[1], (r["off_second"] - r["off_first"]) % cyc == 0)].append(r)
        out[lab]["phase"] = {k: stats(v) for k, v in ph.items()}

for typ in ["digit", "hex"]:
    print(f"\n## {typ} string: per-unit copy accuracy % / verbatim % / BPB on units 1.. (by distance between copies, bytes)\n")
    print("| Model | " + " | ".join(f"D={c}" for c in CONDS[:-1]) + " | unseen (no first copy) |")
    print("|---" * (len(CONDS) + 1) + "|")
    for lab in out:
        cells = []
        for c in CONDS:
            a, e, b = out[lab][(typ, c)]
            cells.append(f"{a:.0f} / {e:.0f} / {b:.2f}")
        print(f"| {lab} | " + " | ".join(cells) + " |")
print("\n## Stride phase: second copy at the same stride phase as the first (identical patches) vs a different phase\n")
for lab in out:
    if "phase" not in out[lab]: continue
    for typ in ["digit", "hex"]:
        s = out[lab]["phase"].get((typ, True)); d = out[lab]["phase"].get((typ, False))
        f = lambda x: "n/a" if x is None else f"acc {x[0]:.0f}% verbatim {x[1]:.0f}% bpb {x[2]:.2f}"
        print(f"{lab:22s} {typ:5s} same phase: {f(s)}   different phase: {f(d)}")
