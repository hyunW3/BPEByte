#!/usr/bin/env python3
"""LAMBADA summary for the paper: overall accuracy +- (main table), paired differences vs the Transformer,
and the in-context / not-in-context split (appendix tab:lambada).

Reads the per-item bits of results/<model>/ds0_seed1234_lambada.json (std_bench output) and the cached
EleutherAI/lambada_openai test split, writes results/lambada_summary.json and prints the tables.

  HF_DATASETS_OFFLINE=1 /path/to/workspace/AUNet/lingua/.venv/bin/python scripts/analyze_lambada.py

Bootstrap: paired item resampling, B=2000. Overall: its own generator, seed 0 (main-table +-). Subsets: one
generator, seed 0, in-context then not-in-context, then the one-sided p (B=20000); this order reproduces
the numbers in the paper (tab:lambada caption, app:lambada).
"""
import json, os, re
import numpy as np
from datasets import load_dataset

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M = ["llama_1.3b", "aunet_1.3b", "bpebyte_1.3b", "blt_1b", "blt_1b_t1609", "hnet_1stage_XL"]
NAME = {"llama_1.3b": "Transformer", "aunet_1.3b": "AUNet", "bpebyte_1.3b": "BPEByte",
        "blt_1b": "BLT theta=1.34", "blt_1b_t1609": "BLT theta=1.61", "hnet_1stage_XL": "H-Net"}
REF = "llama_1.3b"

ds = load_dataset("EleutherAI/lambada_openai", "default", split="test")
ctx, tgt = zip(*(d["text"].rsplit(" ", 1) for d in ds))  # lm-eval: context | " " + last word
tbytes = np.array([len((" " + t).encode()) for t in tgt])
inctx = np.array([re.search(r"\b" + re.escape(t) + r"\b", c) is not None for c, t in zip(ctx, tgt)])

X = {}
for m in M:
    j = json.load(open(f"{HERE}/results/{m}/ds0_seed1234_lambada.json"))
    assert [int(s.split(":")[1]) for s in j["items"]["lambada_openai"]] == list(range(len(tgt)))
    X[m] = np.asarray(j["bits"]["lambada_openai"], float)

def subset(mask, rng, B=2000):
    idx = np.flatnonzero(mask)
    res = rng.integers(0, len(idx), (B, len(idx)))
    boot = {m: 100 * X[m][idx][res].mean(1) for m in M}
    out = {}
    for m in M:
        lo, hi = np.percentile(boot[m], [2.5, 97.5])
        d = boot[m] - boot[REF]
        dlo, dhi = np.percentile(d, [2.5, 97.5])
        out[m] = {"acc": round(100 * X[m][idx].mean(), 2), "half_width": round((hi - lo) / 2, 2),
                  "delta": round(100 * (X[m][idx].mean() - X[REF][idx].mean()), 2),
                  "delta_ci95": [round(dlo, 2), round(dhi, 2)]}
    return {"n": int(len(idx)), "models": out}


summary = {"task": "lambada_openai", "n_items": len(tgt), "metric": "acc (greedy exact match of ' '+last word)",
           "target_bytes_mean": round(float(tbytes.mean()), 2), "in_context_share": round(100 * inctx.mean(), 1),
           "bootstrap": {"B": 2000, "seed": 0, "paired": True},
           "all": subset(np.ones(len(tgt), bool), np.random.default_rng(0))}
rng = np.random.default_rng(0)  # the subsets share one generator, in this order (as for the paper numbers)
summary["in_context"] = subset(inctx, rng)
summary["not_in_context"] = subset(~inctx, rng)

idx = np.flatnonzero(~inctx)
res = rng.integers(0, len(idx), (20000, len(idx)))
summary["not_in_context_one_sided"] = {}
for m in ["bpebyte_1.3b", "aunet_1.3b"]:
    a, b = X[m][idx], X[REF][idx]
    summary["not_in_context_one_sided"][m] = {
        "p_delta_le_0": round(float((a[res].mean(1) - b[res].mean(1) <= 0).mean()), 3),
        "only_this_correct": int(((a == 1) & (b == 0)).sum()), "only_transformer_correct": int(((a == 0) & (b == 1)).sum())}

json.dump(summary, open(f"{HERE}/results/lambada_summary.json", "w"), indent=1)

print(f"n={len(tgt)}  target bytes mean {tbytes.mean():.2f}  in-context {100 * inctx.mean():.1f}%")
for key in ("all", "in_context", "not_in_context"):
    s = summary[key]
    print(f"\n{key} (n={s['n']})")
    for m in M:
        r = s["models"][m]
        print(f"  {NAME[m]:16s} {r['acc']:6.2f} ±{r['half_width']:.2f}   Δ {r['delta']:+6.2f} [{r['delta_ci95'][0]:+.2f}, {r['delta_ci95'][1]:+.2f}]")
print("\nnot-in-context one-sided:", summary["not_in_context_one_sided"])
