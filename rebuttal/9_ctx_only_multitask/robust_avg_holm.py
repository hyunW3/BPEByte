#!/usr/bin/env python3
"""BPEByte vs AUNet on Noise / Typo / Despace with the perturbation applied to (a) the context and the answer
options (the main robustness table) or (b) the context only, on the four main benchmarks (HellaSwag, ARC-Easy,
ARC-Challenge, PIQA) and with BoolQ added (BoolQ is always context-only). Produces the top half of the
"Robustness under other evaluation choices" table (tab:ctx_only).

Statistic (the paper's robustness column): for each benchmark, Delta_t = perturbed - clean accuracy in points
(perturbation variants averaged per item); the column is the mean over benchmarks of |Delta_t|.
Test: paired item bootstrap (B = 10,000, seed 0; items resampled within each benchmark, the same indices for
both models and for the clean / perturbed forms), d = column(BPEByte) - column(AUNet) (negative = BPEByte
degrades less), two-sided p = 2 * min(P(d <= 0), P(d >= 0)) floored at 1/B, Holm step-down over the three
perturbations within each (setting, benchmark set).
Metric: acc_norm; acc on PIQA and BoolQ.  --signed-mean reports |mean_t Delta_t| instead (identical whenever
all per-benchmark changes have the same sign).

Inputs (per-item results under $AUNET_ROOT/runs, written by the robustness drivers of scripts/probes/ROBUSTNESS_PAPER.md
and scripts/probes/boolq_both/):
  robustness_paper1p3b{,_ext}/<model>/results.json       Noise (*_noise_<strategy>_{prompt,both}), 5 strategies
  robustness_typoleet_region/trio_typoctx_<model>/       Typo, context only (8 variants)
  robustness_typoleet_both/trio_typo_<model>/, robustness_paper4task_bpebyte/typo/bpebyte/   Typo, context + options
  robustness_despace_bits/<model>/results.json           Despace: despace (context) / despaceall (context + options)
  BoolQ                                                  boolq_both/boolq_ctx_ci.per_item

  AUNET_ROOT=<data root> python robust_avg_holm.py [--out robust_avg_holm.json] [--signed-mean]
"""
import argparse, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
L = os.environ.get("AUNET_ROOT", "/path/to/workspace/AUNet")
PROBES = os.environ.get("PROBES_DIR", os.path.join(HERE, "..", "..", "scripts", "probes"))
sys.path[:0] = [PROBES, os.path.join(PROBES, "boolq_both")]
import ci_main_table as C              # noqa: E402
import paper_robustness_tables as P    # noqa: E402
import boolq_ctx_ci as Q               # noqa: E402

M = ("aunet", "bpebyte")
AX = ("noise", "typo", "despace")
J = lambda f: json.load(open(f))


def samples(m):
    S = {}
    for d in ("robustness_paper1p3b", "robustness_paper1p3b_ext"):
        S.update(J(f"{L}/runs/{d}/{m}/results.json")["samples"])
    return S


def despace(m, t, variant):
    r = J(f"{L}/runs/robustness_despace_bits/{m}/results.json")["results"]
    met = P._metric(t)
    return (dict(enumerate(r[f"despace_mc_{t}_clean"]["bits"][met])),
            [dict(enumerate(r[f"despace_mc_{t}_{variant}"]["bits"][met]))])


def ctx4(m, t):      # context-only perturbations
    met, S = P._metric(t), samples(m)
    T = J(f"{L}/runs/robustness_typoleet_region/trio_typoctx_{m}/results.json")["samples"]
    return {"noise": (C._vec(S[t], met), [C._vec(S[f"{t}_noise_{s}_prompt"], met) for s in P.NOISE]),
            "typo": (C._vec(T[t], met), [C._vec(T[f"{t}_typoctx_{o}_{l}"], met) for o in P.TYPO for l in P.TYPO_LVL]),
            "despace": despace(m, t, "despace")}


def both4(m, t):     # context + options: the sources of the main robustness table
    met, S = P._metric(t), samples(m)
    tf = f"{P.TL_BPE}/typo/bpebyte/results.json" if m == "bpebyte" else f"{P.TL}/trio_typo_{m}/results.json"
    T = J(tf)["samples"]
    tk = [k for k in sorted(T) if k.startswith(f"{t}_typoboth_")]
    assert len(tk) == 8
    return {"noise": (C._vec(S[t], met), [C._vec(S[f"{t}_noise_{s}_both"], met) for s in P.NOISE]),
            "typo": (C._vec(T[t], met), [C._vec(T[k], met) for k in tk]),
            "despace": despace(m, t, "despaceall")}


def boolq(m):
    d = Q.per_item(m)
    return {ax: (d[ax][0], [d[ax][1]]) for ax in AX}


def arrays(load):    # benchmark -> axis -> model -> per-item signed change (points) on the common items
    out = {}
    for t, f in load.items():
        D = {m: f(m) for m in M}
        out[t] = {}
        for ax in AX:
            ids = None
            for m in M:
                c, vs = D[m][ax]
                s = set(c).intersection(*[set(v) for v in vs])
                ids = s if ids is None else ids & s
            ids = sorted(ids)
            out[t][ax] = {m: 100 * (np.mean([[v[i] for i in ids] for v in D[m][ax][1]], 0)
                                    - np.array([D[m][ax][0][i] for i in ids])) for m in M}
    return out


def holm(p):
    ks = sorted(p, key=p.get)
    o, r = {}, 0.0
    for i, k in enumerate(ks):
        r = max(r, min(1.0, (len(ks) - i) * p[k]))
        o[k] = r
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--out", default=os.path.join(HERE, "robust_avg_holm.json"))
    ap.add_argument("--signed-mean", action="store_true", help="|mean over benchmarks of Delta| instead of mean of |Delta|")
    a = ap.parse_args()
    B = a.B
    # per-benchmark means -> column value; works on scalars (point) and on length-B vectors (bootstrap)
    col = (lambda per_task: np.abs(np.mean(per_task, 0))) if a.signed_mean else (lambda per_task: np.mean(np.abs(per_task), 0))
    ctx = arrays({**{t: (lambda m, t=t: ctx4(m, t)) for t in P.T4}, "boolq": boolq})
    bth = arrays({**{t: (lambda m, t=t: both4(m, t)) for t in P.T4}, "boolq": boolq})
    res = {}
    for sname, A in (("ctx", ctx), ("both", bth)):
        for tname, tasks in (("4task", P.T4), ("5task", P.T4 + ("boolq",))):
            rng = np.random.default_rng(0)
            key = f"{sname}|{tname}"
            res[key] = {}
            idx = {t: rng.integers(0, len(A[t]["noise"]["aunet"]), (B, len(A[t]["noise"]["aunet"]))) for t in tasks}
            for ax in AX:
                pt, bt, per = {}, {}, {}
                for m in M:
                    per[m] = {t: float(A[t][ax][m].mean()) for t in tasks}
                    pt[m] = float(col(np.array([per[m][t] for t in tasks])))
                    bt[m] = col(np.array([A[t][ax][m][idx[t] if len(A[t][ax][m]) == idx[t].shape[1] else
                                                      rng.integers(0, len(A[t][ax][m]), (B, len(A[t][ax][m])))].mean(1)
                                          for t in tasks]))
                D = bt["bpebyte"] - bt["aunet"]
                lo, hi = np.percentile(D, [2.5, 97.5])
                res[key][ax] = dict(bpebyte=pt["bpebyte"], aunet=pt["aunet"], diff=pt["bpebyte"] - pt["aunet"],
                                    lo=float(lo), hi=float(hi), per_task=per,
                                    p_raw=float(max(2 * min((D <= 0).mean(), (D >= 0).mean()), 1 / B)))
            for ax, v in holm({ax: res[key][ax]["p_raw"] for ax in AX}).items():
                res[key][ax]["p_holm"] = float(v)
    json.dump(res, open(a.out, "w"), indent=1)
    name = {"both|4task": "Context + options | 4 main", "both|5task": "Context + options | + BoolQ",
            "ctx|4task": "Context only | 4 main", "ctx|5task": "Context only | + BoolQ"}
    print("| Perturbed | Benchmarks | " + " | ".join(x.capitalize() for x in AX) + " |   (BPEByte / AUNet, * = p_Holm < 0.05)")
    print("|---|---|" + "---|" * len(AX))
    for key in ("both|4task", "both|5task", "ctx|4task", "ctx|5task"):
        print(f"| {name[key]} | " + " | ".join(
            f"{res[key][ax]['bpebyte']:.1f} / {res[key][ax]['aunet']:.1f}{'*' if res[key][ax]['p_holm'] < 0.05 else ''}"
            f" (p_Holm {res[key][ax]['p_holm']:.4f})" for ax in AX) + " |")


if __name__ == "__main__":
    main()
