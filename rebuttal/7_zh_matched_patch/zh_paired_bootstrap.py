"""Paired item-level bootstrap for the Chinese 300M models, following the paper's evaluation protocol:
  - CIs: 95% percentile interval half-widths from 2,000 resamples; items drawn with replacement within each task,
    the SAME draws for every model and (robustness) for the clean and perturbed copies.
  - Pairwise tests: 10,000 paired resamples, two-sided p = 2 * min tail at zero, Holm step-down across all tests.
    Differences are signed so positive favours the first model (higher acc, or smaller |dAcc|).
Inputs: per-item correctness in <run>/nosp_full/<final step>/results.json["samples"] (no-space scoring).
Metrics: acc for XWinograd, acc_norm for HellaSwag-zh / C3 (as in the paper); robustness = |dAcc| per perturbation
group, averaged over C3 + HellaSwag-zh.
  ZH_RUNS=<dir with the run directories> python zh_paired_bootstrap.py [out.json]   # CPU only
"""
import json, os, sys, numpy as np
from zh_models import RUNS as D, MODELS as _MODELS, REFERENCE

MODELS = [(lab, run) for lab, run, _, _ in _MODELS]
OUT = sys.argv[1] if len(sys.argv) > 1 else "zh_paired_bootstrap.json"
TASKS = [("XWino", "xwinograd_zh", "acc"), ("HellaSwag", "hellaswag_zh", "acc_norm"), ("C3", "c3_zh", "acc_norm")]
GROUPS = {"Noise": ["drop", "repeat", "spacing"], "Typo": ["swap"], "Homophone": ["homophone_char", "homophone_word"],
          "Glyph": ["shape"], "Script": ["traditional", "pinyin_full", "pinyin_initials"], "Zero-width": ["zerowidth"]}
ROB = ["hellaswag_zh", "c3_zh"]
PAIRS = [(REFERENCE, lab) for lab, _ in MODELS if lab != REFERENCE]
B_CI, B_TEST, CHUNK = 2000, 10000, 500

# ---- load: col[(model, task, variant)] = 0/1 vector ordered by doc_id; check items align across models
cols, ref_hash = {}, {}
for lab, run in MODELS:
    step = sorted(s for s in os.listdir(f"{D}/{run}/nosp_full") if s.isdigit())[-1]
    S = json.load(open(f"{D}/{run}/nosp_full/{step}/results.json"))["samples"]
    def take(key, metric):
        L = sorted(S[key], key=lambda x: x["doc_id"]); h = [x["doc_hash"] for x in L]
        assert ref_hash.setdefault(key, h) == h, f"{run}: items of {key} differ from first model"
        return np.array([float(x[metric]) for x in L])
    for _, t, m in TASKS: cols[(lab, t, "clean")] = take(f"{t}_nosp", m)
    for t in ROB:
        for vs in GROUPS.values():
            for v in vs: cols[(lab, t, v)] = take(f"{t}_p_{v}_nosp", "acc_norm")
    print(f"loaded {lab:22s} {run} step {int(step)}")

tasks = sorted({k[1] for k in cols}); keys = {t: [k for k in cols if k[1] == t] for t in tasks}
M = {t: np.stack([cols[k] for k in keys[t]], 1) for t in tasks}          # (n_items, n_cols) per task
n = {t: M[t].shape[0] for t in tasks}

def stats(means):  # means: {key: (R,) array of resampled accuracies} -> {(model, measure): (R,)}
    out = {}
    for lab, _ in MODELS:
        acc = {name: 100 * means[(lab, t, "clean")] for name, t, _ in TASKS}
        out.update({(lab, k): v for k, v in acc.items()}); out[(lab, "Avg3")] = np.mean(list(acc.values()), 0)
        g = {k: 100 * np.mean([np.abs(means[(lab, t, v)] - means[(lab, t, "clean")]) for t in ROB for v in vs], 0)
             for k, vs in GROUPS.items()}
        out.update({(lab, f"rob:{k}"): v for k, v in g.items()}); out[(lab, "rob:Avg")] = np.mean(list(g.values()), 0)
    return out

def boot(R, seed):  # multinomial resample weights per task, shared by every model / variant column
    rng = np.random.default_rng(seed); acc = {}
    for t in tasks:
        parts = []
        for s in range(0, R, CHUNK):
            r = min(CHUNK, R - s); W = rng.multinomial(n[t], np.full(n[t], 1 / n[t]), size=r)
            parts.append(W @ M[t] / n[t])
        res = np.concatenate(parts)
        for j, k in enumerate(keys[t]): acc[k] = res[:, j]
    return stats(acc)

point = stats({k: np.array([v.mean()]) for k, v in cols.items()}); point = {k: float(v[0]) for k, v in point.items()}
ci = boot(B_CI, 0)
hw = {k: float((np.percentile(v, 97.5) - np.percentile(v, 2.5)) / 2) for k, v in ci.items()}
MEAS = [t[0] for t in TASKS] + ["Avg3"] + [f"rob:{k}" for k in GROUPS] + ["rob:Avg"]

tb = boot(B_TEST, 1); tests = []
for a, b in PAIRS:
    for m in MEAS:
        sgn = -1 if m.startswith("rob:") else 1                         # positive favours a
        d = sgn * (tb[(a, m)] - tb[(b, m)]); d0 = sgn * (point[(a, m)] - point[(b, m)])
        p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
        tests.append(dict(a=a, b=b, measure=m, delta=d0, lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)), p=p))
order = sorted(range(len(tests)), key=lambda i: tests[i]["p"]); run_max = 0
for rank, i in enumerate(order):                                          # Holm step-down
    run_max = max(run_max, min(1.0, (len(tests) - rank) * tests[i]["p"])); tests[i]["p_holm"] = run_max

# ---- print
print(f"\n## Per-model accuracy, 95% paired-bootstrap half-widths ({B_CI} resamples)\n")
print("| Model | " + " | ".join(MEAS) + " |"); print("|---" * (len(MEAS) + 1) + "|")
for lab, _ in MODELS:
    print(f"| {lab} | " + " | ".join(f"{point[(lab, m)]:.1f}±{hw[(lab, m)]:.1f}" for m in MEAS) + " |")
print(f"\n## Pairwise paired-bootstrap tests ({B_TEST} resamples, Holm over {len(tests)} tests; + favours first model)\n")
print("| Pair | " + " | ".join(MEAS) + " |"); print("|---" * (len(MEAS) + 1) + "|")
for a, b in PAIRS:
    row = [t for t in tests if t["a"] == a and t["b"] == b]
    cell = lambda t: (f"**{t['delta']:+.1f}** ({t['p_holm']:.3f})" if t["p_holm"] < 0.05 else f"{t['delta']:+.1f} ({t['p_holm']:.2f})")
    print(f"| {a} − {b} | " + " | ".join(cell(t) for t in row) + " |")
print("\n## Difference CIs (95% percentile, paired)\n")
for t in tests:
    if t["measure"] in ("XWino", "HellaSwag", "C3", "Avg3", "rob:Avg"):
        print(f"{t['a']:>9s} − {t['b']:<22s} {t['measure']:9s} {t['delta']:+5.2f} [{t['lo']:+5.2f}, {t['hi']:+5.2f}]  p={t['p']:.4f} p_holm={t['p_holm']:.4f}")
json.dump({"point": {f"{a}|{m}": v for (a, m), v in point.items()}, "hw": {f"{a}|{m}": v for (a, m), v in hw.items()},
           "tests": tests}, open(OUT, "w"), indent=1)
print(f"\nwrote {OUT}")
