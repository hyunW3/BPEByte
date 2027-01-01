#!/usr/bin/env python3
"""Chinese S-NIAH summary from <run>/sniah_zh/<step>/results.json (lm-eval samples; acc = is_greedy exact).
Per model: accuracy per (task, length) cell, task mean over the 4 lengths, 3-task mean (= paper's S-NIAH column).
95% CIs: paired item bootstrap (2,000 resamples, items drawn within each cell, same draws for every model).
Pairwise: the reference model (BPEByte) minus each model, 10,000 paired resamples, two-sided p, Holm.
Also accuracy by needle-depth quintile per task (all lengths pooled).
  ZH_RUNS=<dir with the run directories> python summarize_zh.py"""
import json, os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from zh_models import RUNS as D, MODELS as _MODELS, REFERENCE  # noqa: E402
MODELS = [(lab, run) for lab, run, _, _ in _MODELS]
TASKS, LENS = ["sniah1", "sniah2", "sniah3"], [1024, 2048, 4096, 8192]

X, meta = {}, None
for lab, run in MODELS:
    d = f"{D}/{run}/sniah_zh"
    if not os.path.isdir(d): continue
    s = sorted(x for x in os.listdir(d) if x.isdigit())[-1]; p = f"{d}/{s}/results.json"
    if not os.path.exists(p): continue
    S = sorted(json.load(open(p))["samples"]["sniah_zh"], key=lambda r: r["doc_id"])
    m = [(r["doc"]["task"], int(r["doc"]["length"]), r["doc"]["depth"]) for r in S]
    assert meta is None or meta == m; meta = m
    X[lab] = np.array([float(r["acc"]) for r in S])
labs = [l for l, _ in MODELS if l in X]
cells = {(t, n): np.array([i for i, (tt, nn, _) in enumerate(meta) if tt == t and nn == n]) for t in TASKS for n in LENS}
depth = np.array([dp for _, _, dp in meta])

def stats(idx):  # idx: {cell: item indices} -> {lab: {cell acc, task means, mean3}}
    out = {}
    for l in labs:
        c = {k: X[l][v].mean() for k, v in idx.items()}
        tm = {t: np.mean([c[(t, n)] for n in LENS]) for t in TASKS}
        out[l] = {**{f"{t}/{n}": c[(t, n)] for t, n in c}, **tm, "mean3": np.mean(list(tm.values()))}
    return out

def boot(R, seed):
    rng = np.random.default_rng(seed)
    return [stats({k: v[rng.integers(0, len(v), len(v))] for k, v in cells.items()}) for _ in range(R)]

pt = stats(cells); bs = boot(2000, 0)
hw = lambda l, k: (np.percentile([b[l][k] for b in bs], 97.5) - np.percentile([b[l][k] for b in bs], 2.5)) / 2
cols = TASKS + ["mean3"]
print("## S-NIAH-zh accuracy (task = mean over 1k/2k/4k/8k B; ± 95% paired bootstrap)\n")
print("| Model | S-NIAH-1 | S-NIAH-2 | S-NIAH-3 | 3-task mean |"); print("|---|---|---|---|---|")
for l in labs: print(f"| {l} | " + " | ".join(f"{100*pt[l][k]:.1f}±{100*hw(l,k):.1f}" for k in cols) + " |")
print("\n## Per cell (%)\n")
hdr = [f"{t}/{n}" for t in TASKS for n in LENS]
print("| Model | " + " | ".join(h.replace("sniah", "S") for h in hdr) + " |"); print("|---" * (len(hdr) + 1) + "|")
for l in labs: print(f"| {l} | " + " | ".join(f"{100*pt[l][h]:.0f}" for h in hdr) + " |")
print("\n## By needle depth quintile (all lengths pooled, %)\n")
print("| Model | task | 0-.2 | .2-.4 | .4-.6 | .6-.8 | .8-1 |"); print("|---|---|---|---|---|---|---|")
for l in labs:
    for t in TASKS:
        it = np.array([i for i, (tt, _, _) in enumerate(meta) if tt == t]); q = np.minimum((depth[it] * 5).astype(int), 4)
        print(f"| {l} | {t} | " + " | ".join(f"{100*X[l][it][q==k].mean():.0f}" for k in range(5)) + " |")
if REFERENCE in X:
    tb = boot(10000, 1); tests = []
    for l in labs:
        if l == REFERENCE: continue
        for k in cols:
            d = np.array([b[REFERENCE][k] - b[l][k] for b in tb])
            tests.append([l, k, pt[REFERENCE][k] - pt[l][k], np.percentile(d, 2.5), np.percentile(d, 97.5),
                          min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))])
    o = sorted(range(len(tests)), key=lambda i: tests[i][5]); mx = 0
    for r, i in enumerate(o): mx = max(mx, min(1.0, (len(tests) - r) * tests[i][5])); tests[i].append(mx)
    print(f"\n## {REFERENCE} − model (points; 95% paired CI; Holm over {len(tests)} tests)\n")
    for l, k, d0, lo, hi, p, ph in tests:
        print(f"{REFERENCE} − {l:22s} {k:6s} {100*d0:+6.1f} [{100*lo:+6.1f}, {100*hi:+6.1f}]  p={p:.4f}  p_holm={ph:.4f}")
