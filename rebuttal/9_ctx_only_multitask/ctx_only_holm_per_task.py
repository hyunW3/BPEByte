#!/usr/bin/env python3
"""Per-benchmark BPEByte vs AUNet under context-only Noise / Typo / Despace on HellaSwag, ARC-Easy, ARC-Challenge
and PIQA (first 2,000 items), with the protocol of boolq_ctx_holm.py: paired item bootstrap (B = 10,000, seed 0),
d = |Delta_BPEByte| - |Delta_AUNet| (positive = AUNet degrades less), two-sided p floored at 1/B, Holm over the
three perturbations within each benchmark. Metric acc_norm (PIQA acc). Inputs as robust_avg_holm.py (context-only).

  AUNET_ROOT=<data root> python ctx_only_holm_per_task.py [--out ctx_only_holm_per_task.json]
"""
import argparse, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import robust_avg_holm as R   # noqa: E402  (loaders: ctx4, holm; sets up the scripts/probes imports)

P, M, AX = R.P, R.M, R.AX


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--out", default=os.path.join(HERE, "ctx_only_holm_per_task.json"))
    a = ap.parse_args()
    A = R.arrays({t: (lambda m, t=t: R.ctx4(m, t)) for t in P.T4})
    rng = np.random.default_rng(0)
    res = {}
    for t in P.T4:
        res[t] = {}
        for ax in AX:
            dl = A[t][ax]
            n = len(dl["aunet"])
            idx = rng.integers(0, n, (a.B, n))
            D = np.abs(dl["bpebyte"][idx].mean(1)) - np.abs(dl["aunet"][idx].mean(1))
            lo, hi = np.percentile(D, [2.5, 97.5])
            res[t][ax] = dict(n=n, d_bpebyte=float(dl["bpebyte"].mean()), d_aunet=float(dl["aunet"].mean()),
                              diff=float(abs(dl["bpebyte"].mean()) - abs(dl["aunet"].mean())), lo=float(lo), hi=float(hi),
                              p_raw=float(max(2 * min((D <= 0).mean(), (D >= 0).mean()), 1 / a.B)))
        for ax, v in R.holm({ax: res[t][ax]["p_raw"] for ax in AX}).items():
            res[t][ax]["p_holm3"] = float(v)
    json.dump(res, open(a.out, "w"), indent=1)
    for ax in AX:
        print(f"\n{ax}\n| benchmark | n | Delta BPEByte | Delta AUNet | |BPEByte| - |AUNet| [95% CI] | p_raw | p_Holm(3) |\n|---|---|---|---|---|---|---|")
        for t in P.T4:
            v = res[t][ax]
            print(f"| {P.TNAME[t]} | {v['n']} | {v['d_bpebyte']:+.2f} | {v['d_aunet']:+.2f} | {v['diff']:+.2f} "
                  f"[{v['lo']:+.2f}, {v['hi']:+.2f}] | {v['p_raw']:.4f} | {v['p_holm3']:.4f} |")


if __name__ == "__main__":
    main()
