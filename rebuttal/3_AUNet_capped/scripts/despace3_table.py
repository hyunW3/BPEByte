"""Despace on HS / ARC-E / PIQA (the Table 4 task set): context-only and context+options drops (pert - clean, points).
100M: 3 seeds, Delta vs OnlineBPE of the same seed (paired item bootstrap per seed, k/3 = seeds whose CI excludes 0).
1B: inference-time caps, Delta vs BPEByte (paired item bootstrap).
Run from the robustness OUT parent (holding out/ as seed_table.py expects):
  python despace3_table.py <run_despace1b.sh out dir> <paper despace dir>"""
import json, os, sys, numpy as np
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "seed_table.py")).read().split("res = {}")[0])
T3 = ("hellaswag", "arc_easy", "piqa")
K.update({"ctx": [(t, "despace") for t in T3], "both": [(t, "despaceall") for t in T3]})
G = [("OnlineBPE (Llama 3)", ["rg_snapshot_repro"]), ("Non-BPE: Fixed Pattern / n-gram / LZW", ["stride4p57", "rg_randtrie_mcr", "rg_lzw"]),
     ("AU-Net", ["aunet_snap"]), ("AU-Net + fixed cap 9 B", ["aunet_bcap9"]), ("AU-Net + regex cap 8 chars", ["aunet_wcap8"])]
res = {"100M": {}, "1B": {}}
print("### 100M (3 seeds)\n| Parser | context only (HS/ARC-E/PIQA) | context+options (HS/ARC-E/PIQA) |\n|---|---:|---:|")
for lab, arms in G:
    cells = []; res["100M"][lab] = {}
    for k in ("ctx", "both"):
        vs, ds = [], []
        for s in (777, 778, 779):
            rs = [run(a, s) for a in arms]; b = run("rg_snapshot_repro", s)
            v = np.mean([drop(r, F, k) for r in rs]); vs.append(v)
            if arms != ["rg_snapshot_repro"]:
                d = np.array([np.mean([drop(r, i, k) for r in rs]) - drop(b, i, k) for i in I]); lo, hi = np.percentile(d, [2.5, 97.5])
                ds.append((float(v - drop(b, F, k)), float(lo), float(hi)))
        c = f"{np.mean(vs):.1f} ± {np.std(vs, ddof=1):.1f}"
        if ds: c += f" (Δ {np.mean([x[0] for x in ds]):+.1f}, {sum(1 for x in ds if x[2] < 0 or x[1] > 0)}/3)"
        cells.append(c); res["100M"][lab][k] = {"seeds": [float(x) for x in vs], "delta": ds}
    print(f"| {lab} | " + " | ".join(cells) + " |")
O, P = sys.argv[1], sys.argv[2]; M1 = {t: ("acc" if t == "piqa" else "acc_norm") for t in T3}
S = [("BPEByte", f"{P}/bpebyte/results.json"), ("AU-Net", f"{P}/aunet/results.json"),
     ("+ fixed cap 10 B", f"{O}/bcap10/results.json"), ("+ fixed cap 9 B", f"{O}/bcap9/results.json"),
     ("+ regex cap 9 chars", f"{O}/wcap9/results.json"), ("+ regex cap 8 chars", f"{O}/wcap8/results.json")]
R1 = {k: json.load(open(p))["results"] for k, p in S}
gg = lambda k, t, v: np.array(R1[k][f"despace_mc_{t}_{v}"]["bits"][M1[t]], float)
n1 = {t: len(gg("AU-Net", t, "clean")) for t in T3}; rng1 = np.random.default_rng(0); I1 = [{t: rng1.integers(0, n1[t], n1[t]) for t in T3} for _ in range(2000)]
F1 = {t: slice(None) for t in T3}
dr = lambda k, idx, kk: np.mean([100 * (gg(k, t, v)[idx[t]].mean() - gg(k, t, "clean")[idx[t]].mean()) for t, v in K[kk]])
print("\n### 1B (inference-time cap, 1 run)\n| Model | context only (HS/ARC-E/PIQA) | context+options (HS/ARC-E/PIQA) |\n|---|---:|---:|")
for k, _ in S:
    cells = []; res["1B"][k] = {}
    for kk in ("ctx", "both"):
        v = dr(k, F1, kk); c = f"{v:.1f}"; dd = None
        if k != "BPEByte":
            d = np.array([dr(k, i, kk) - dr("BPEByte", i, kk) for i in I1]); lo, hi = np.percentile(d, [2.5, 97.5]); x = v - dr("BPEByte", F1, kk)
            c += f" (Δ {x:+.1f}{'*' if hi < 0 or lo > 0 else ''})"; dd = (float(x), float(lo), float(hi))
        cells.append(c); res["1B"][k][kk] = {"value": float(v), "delta": dd}
    print(f"| {k} | " + " | ".join(cells) + " |")
json.dump(res, open("despace3_table.json", "w"), indent=1)
