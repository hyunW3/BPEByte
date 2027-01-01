#!/usr/bin/env python3
"""1B block of tab:aunet_capped: BPEByte, AUNet and AUNet with a patch-length cap applied at inference, with the
Despace definition of the main robustness table: HellaSwag / ARC-Easy / ARC-Challenge / PIQA, first 2,000 items
per task, acc_norm (PIQA acc); Clean / Despaced = 4-task means, Delta = mean over tasks of |despaceall - clean|.
+- = half-width of the 95% item-bootstrap interval (B = 2,000, seed 0; the same item indices for every model).
UUID = S-NIAH-3 exact match over its 1,000 items (four length cells of 250), +- from a bootstrap over the items.
B/patch (clean / despaced) is read from bpp_bench.py outputs when given.

  python table2_def_1b.py <paper despace dir> <cap despace dir> [--niah <tag>=<items.jsonl> ...]
                          [--bpp <tag>=<bpp_bench json>:<key> ...] [--out table2_def_1b.json]
    <paper despace dir>  {bpebyte,aunet}/results.json of the paper's despace_mc runs (per-item results)
    <cap despace dir>    <cap>/results.json from run_despace1b.sh / run_cap4_1b.sh (bcap9, wcap8, aunet1b_bcap4, aunet1b_wcap4, ...)
    tags                 bpebyte aunet bcap4 wcap4 bcap9 wcap8 bcap10 wcap9
"""
import argparse, collections, json, os

import numpy as np

T4 = ("hellaswag", "arc_easy", "arc_challenge", "piqa")
M = {t: ("acc" if t == "piqa" else "acc_norm") for t in T4}
LAB = {"bpebyte": "BPEByte", "aunet": "AUNet", "bcap4": "+ fixed cap 4 B", "wcap4": "+ regex cap 4 chars",
       "bcap9": "+ fixed cap 9 B", "wcap8": "+ regex cap 8 chars", "bcap10": "+ fixed cap 10 B", "wcap9": "+ regex cap 9 chars"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paper")
    ap.add_argument("caps")
    ap.add_argument("--niah", nargs="*", default=[])
    ap.add_argument("--bpp", nargs="*", default=[])
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--out", default="table2_def_1b.json")
    a = ap.parse_args()
    S = {"bpebyte": f"{a.paper}/bpebyte/results.json", "aunet": f"{a.paper}/aunet/results.json"}
    for t in ("bcap4", "wcap4", "bcap9", "wcap8", "bcap10", "wcap9"):
        for p in (f"{a.caps}/{t}/results.json", f"{a.caps}/aunet1b_{t}/results.json"):
            if os.path.exists(p):
                S[t] = p
    R = {k: json.load(open(p))["results"] for k, p in S.items()}
    g = lambda k, t, v: np.array(R[k][f"despace_mc_{t}_{v}"]["bits"][M[t]], float)
    n = {t: len(g("aunet", t, "clean")) for t in T4}
    rng = np.random.default_rng(0)
    I = [{t: rng.integers(0, n[t], n[t]) for t in T4} for _ in range(a.B)]
    F = {t: slice(None) for t in T4}
    cl = lambda k, i: np.mean([100 * g(k, t, "clean")[i[t]].mean() for t in T4])
    dp = lambda k, i: np.mean([100 * g(k, t, "despaceall")[i[t]].mean() for t in T4])
    ad = lambda k, i: np.mean([abs(100 * (g(k, t, "despaceall")[i[t]].mean() - g(k, t, "clean")[i[t]].mean())) for t in T4])
    hw = lambda f, k: (lambda b: (np.percentile(b, 97.5) - np.percentile(b, 2.5)) / 2)([f(k, i) for i in I])
    bpp = {}
    for x in a.bpp:
        tag, rest = x.split("=", 1)
        path, key = rest.rsplit(":", 1)
        e = json.load(open(path))[key]
        bpp[tag] = (e["downstream_4task"]["bpp"], e["despace_4task"]["bpp"])
    niah = {}
    r2 = np.random.default_rng(0)
    for x in a.niah:
        tag, path = x.split("=", 1)
        d = collections.defaultdict(list)
        for l in open(path):
            z = json.loads(l)
            if z["cell"].startswith("sniah3/"):
                d[z["cell"]].append(z["exact"])
        v = np.concatenate([np.array(x, float) for _, x in sorted(d.items())])     # equal-sized cells: pooled mean = mean of cells
        bs = 100 * v[r2.integers(0, len(v), (a.B, len(v)))].mean(1)
        niah[tag] = (float(100 * v.mean()), float((np.percentile(bs, 97.5) - np.percentile(bs, 2.5)) / 2))
    out = {}
    print("| Model | B/patch | Clean | Despaced | Delta | UUID |\n|---|---|---|---|---|---|")
    for k in S:
        r = dict(clean=cl(k, F), clean_pm=hw(cl, k), despaced=dp(k, F), despaced_pm=hw(dp, k), delta=ad(k, F), delta_pm=hw(ad, k),
                 bpp=bpp.get(k), uuid=niah.get(k))
        out[k] = r
        b = "-" if not r["bpp"] else f"{r['bpp'][0]:.2f} / {r['bpp'][1]:.2f}"
        u = "-" if not r["uuid"] else f"{r['uuid'][0]:.1f} +- {r['uuid'][1]:.1f}"
        print(f"| {LAB[k]} | {b} | {r['clean']:.1f} +- {r['clean_pm']:.1f} | {r['despaced']:.1f} +- {r['despaced_pm']:.1f} | "
              f"{r['delta']:.1f} +- {r['delta_pm']:.1f} | {u} |")
    json.dump(out, open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
