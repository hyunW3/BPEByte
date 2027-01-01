#!/usr/bin/env python3
"""BoolQ with context-only perturbations (tab:boolq_robust): pairwise significance among the matched models on
Noise / Typo / Despace. Paired item bootstrap (B = 10,000, seed 0; the same resample for every model and for the
clean / perturbed forms), d = |Delta_B| - |Delta_A| (positive = model A degrades less), two-sided
p = 2 * min(P(d <= 0), P(d >= 0)) floored at 1/B, Holm step-down over (i) the three perturbations for
BPEByte vs AUNet and (ii) all 3 pairs x 3 perturbations. Per-item data: scripts/probes/boolq_both/boolq_ctx_ci.per_item.

  AUNET_ROOT=<data root> python boolq_ctx_holm.py [--out boolq_ctx_holm.json] [--axes noise,typo,despace]

The Holm family is the set of perturbations given by --axes (default: the three rows of tab:boolq_robust).
The p_Holm = 0.005 quoted in the paper for BPEByte vs AUNet under Typo was computed over the family
noise,typo,leet (3 x 0.0016); over noise,typo,despace the same test gives 0.003.
"""
import argparse, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.environ.get("PROBES_DIR", os.path.join(HERE, "..", "..", "scripts", "probes"))
sys.path[:0] = [PROBES, os.path.join(PROBES, "boolq_both")]
import boolq_ctx_ci as Q   # noqa: E402

M = ("llama", "aunet", "bpebyte")
PAIRS = (("bpebyte", "aunet"), ("bpebyte", "llama"), ("aunet", "llama"))


def holm(p):
    ks = sorted(p, key=p.get)
    out, run = {}, 0.0
    for i, k in enumerate(ks):
        run = max(run, min(1.0, (len(ks) - i) * p[k]))
        out[k] = run
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--out", default=os.path.join(HERE, "boolq_ctx_holm.json"))
    ap.add_argument("--axes", default="noise,typo,despace", help="perturbations forming the Holm family")
    a = ap.parse_args()
    AX = tuple(a.axes.split(","))
    data = {m: Q.per_item(m) for m in M}
    rng = np.random.default_rng(0)
    res = {}
    for ax in AX:
        ids = sorted(set.intersection(*[set(data[m][ax][0]) & set(data[m][ax][1]) for m in M]))
        A = {m: (np.array([data[m][ax][0][i] for i in ids], float), np.array([data[m][ax][1][i] for i in ids], float)) for m in M}
        idx = rng.integers(0, len(ids), size=(a.B, len(ids)))
        dl = {m: 100 * (A[m][1] - A[m][0]) for m in M}          # per-item signed change
        pt = {m: dl[m].mean() for m in M}
        bt = {m: dl[m][idx].mean(1) for m in M}
        for x, y in PAIRS:
            D = np.abs(bt[y]) - np.abs(bt[x])
            lo, hi = np.percentile(D, [2.5, 97.5])
            res[f"{ax}|{x}|{y}"] = dict(n=len(ids), delta_a=float(pt[x]), delta_b=float(pt[y]), diff=float(abs(pt[y]) - abs(pt[x])),
                                        lo=float(lo), hi=float(hi),
                                        p_raw=float(max(2 * min((D <= 0).mean(), (D >= 0).mean()), 1 / a.B)))
    p3 = holm({k: v["p_raw"] for k, v in res.items() if k.endswith("|bpebyte|aunet")})
    p9 = holm({k: v["p_raw"] for k, v in res.items()})
    for k in res:
        res[k]["p_holm3"] = p3.get(k)
        res[k]["p_holm9"] = p9[k]
    json.dump(res, open(a.out, "w"), indent=1)
    print("| perturbation | pair (A vs B) | Delta_A | Delta_B | |Delta_B| - |Delta_A| [95% CI] | p_raw | p_Holm(BPEByte vs AUNet) | p_Holm(all pairs) |")
    print("|---|---|---|---|---|---|---|---|")
    for k, v in res.items():
        ax, x, y = k.split("|")
        h3 = "-" if v["p_holm3"] is None else f"{v['p_holm3']:.4f}"
        print(f"| {ax} | {x} vs {y} | {v['delta_a']:+.2f} | {v['delta_b']:+.2f} | {v['diff']:+.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}] | "
              f"{v['p_raw']:.4f} | {h3} | {v['p_holm9']:.4f} |")


if __name__ == "__main__":
    main()
