"""1B AUNet Despace with an inference-time patch cap vs the paper 1B AUNet / BPEByte runs.
Paper Despace = 4-task mean of |both - clean| (axis_absdelta); also HS context-only drop and the signed 4-task mean.
Paired item bootstrap (B=2000, seed 0) over the shared 2000/2000/1172/1838 items.
Paper runs: <paper>/{aunet,bpebyte}/results.json = the 1B despace_mc runs with DESPACE_BITS=1 (paper protocol).
  python despace1b_table.py <run_despace1b.sh out dir> <paper despace dir>"""
import json, os, sys, numpy as np
O, P = sys.argv[1], sys.argv[2]
T4 = ("hellaswag", "arc_easy", "arc_challenge", "piqa"); M = {t: ("acc" if t == "piqa" else "acc_norm") for t in T4}
SRC = {"AUNet 1B (paper)": f"{P}/aunet/results.json",
       "BPEByte 1B (paper)": f"{P}/bpebyte/results.json",
       "AUNet 1B re-evaluated (no cap)": f"{O}/base/results.json",
       "+ inference-time fixed cap 10 B": f"{O}/bcap10/results.json", "+ inference-time fixed cap 9 B": f"{O}/bcap9/results.json",
       "+ inference-time regex cap 9 chars": f"{O}/wcap9/results.json", "+ inference-time regex cap 8 chars": f"{O}/wcap8/results.json"}
BP = {"AUNet 1B (paper)": 4.89, "BPEByte 1B (paper)": 4.64, "AUNet 1B re-evaluated (no cap)": 4.89, "+ inference-time fixed cap 10 B": 4.68,
      "+ inference-time fixed cap 9 B": 4.55, "+ inference-time regex cap 9 chars": 4.68, "+ inference-time regex cap 8 chars": 4.53}
R = {k: json.load(open(p))["results"] for k, p in SRC.items() if os.path.exists(p)}
g = lambda k, t, v: np.array(R[k][f"despace_mc_{t}_{v}"]["bits"][M[t]], float)
rng = np.random.default_rng(0); n = {t: len(g("AUNet 1B (paper)", t, "clean")) for t in T4}
I = [{t: rng.integers(0, n[t], n[t]) for t in T4} for _ in range(2000)]; F = {t: slice(None) for t in T4}
def stat(k, idx, kind):
    if kind == "paper":   # paper Despace: mean_t |both - clean|
        return np.mean([100 * abs(g(k, t, "despaceall")[idx[t]].mean() - g(k, t, "clean")[idx[t]].mean()) for t in T4])
    if kind == "hs":
        return 100 * (g(k, "hellaswag", "despace")[idx["hellaswag"]].mean() - g(k, "hellaswag", "clean")[idx["hellaswag"]].mean())
    if kind == "ctx":
        return np.mean([100 * (g(k, t, "despace")[idx[t]].mean() - g(k, t, "clean")[idx[t]].mean()) for t in T4])
    if kind == "clean":
        return np.mean([100 * g(k, t, "clean")[idx[t]].mean() for t in T4])
    if kind == "pert":
        return np.mean([100 * g(k, t, "despaceall")[idx[t]].mean() for t in T4])
REFS = ("AUNet 1B (paper)", "BPEByte 1B (paper)")
boot = {k: {kind: np.array([stat(k, i, kind) for i in I]) for kind in ("paper", "hs", "ctx")} for k in R}
print("| Condition | B/patch | clean (4 tasks) | after despace (both) | **Despace \\|Δ\\| (paper definition)** | Δ vs AUNet | Δ vs BPEByte | context only (4 tasks) | HS context only | Δ HS vs BPEByte |")
print("|---|---:|---:|---:|---:|---|---|---:|---:|---|")
f = lambda x, lo, hi: f"{x:+.1f} [{lo:+.1f}, {hi:+.1f}]" + ("*" if lo > 0 or hi < 0 else "")
for k in R:
    cells = [k, f"{BP[k]:.2f}", f"{stat(k, F, 'clean'):.1f}", f"{stat(k, F, 'pert'):.1f}", f"{stat(k, F, 'paper'):.1f}"]
    for ref, kind in ((REFS[0], "paper"), (REFS[1], "paper")):
        if k == ref: cells.append("—"); continue
        d = boot[k][kind] - boot[ref][kind]; lo, hi = np.percentile(d, [2.5, 97.5]); cells.append(f(stat(k, F, kind) - stat(ref, F, kind), lo, hi))
    cells += [f"{stat(k, F, 'ctx'):+.1f}", f"{stat(k, F, 'hs'):+.1f}"]
    if k == REFS[1]: cells.append("—")
    else:
        d = boot[k]["hs"] - boot[REFS[1]]["hs"]; lo, hi = np.percentile(d, [2.5, 97.5]); cells.append(f(stat(k, F, "hs") - stat(REFS[1], F, "hs"), lo, hi))
    print("| " + " | ".join(cells) + " |")
if "AUNet 1B re-evaluated (no cap)" in R:
    same = all(np.array_equal(g("AUNet 1B re-evaluated (no cap)", t, v), g("AUNet 1B (paper)", t, v)) for t in T4 for v in ("clean", "despace", "despaceans", "despaceall"))
    flips = sum(int((g("AUNet 1B re-evaluated (no cap)", t, v) != g("AUNet 1B (paper)", t, v)).sum()) for t in T4 for v in ("clean", "despaceall"))
    print(f"\nre-evaluation (no cap) vs paper per-item: identical={same}, flips(clean+both)={flips}")
