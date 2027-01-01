"""Despace vs patch length (AUNet cap arms), multi-seed: despace drops (pert - clean, pp) HS ctx-only / HS+ARC-E ctx-only / both (4 tasks) and S-NIAH.
Per arm: mean ± sd over seeds 777/778/779. Delta vs OnlineBPE: per-seed paired difference (same seed), sign count, and a
95% item-bootstrap CI of the 3-seed MEAN difference (same item indices for every run, B=2000, seed 0).
  python despace_cap_seeds.py <robustness OUT root> [<OUT root holding the seed-777 arms listed in MISS, if elsewhere>]  -> despace_cap_seeds.json"""
import json, os, sys, collections, numpy as np, statistics as st
R = sys.argv[1]; R777 = sys.argv[2] if len(sys.argv) > 2 else R
MISS = {"stride4p57", "rg_llama3_V32k", "rg_o200k", "rg_randtrie_mcr", "rg_lzw", "rg_gpt2", "rg_qwen2", "rg_lz78", "lb_aunet_100M"}
od = lambda r: R777 if r in MISS else R
T4 = ("hellaswag", "arc_easy", "arc_challenge", "piqa"); M = {t: ("acc" if t == "piqa" else "acc_norm") for t in T4}
K = {"hs": [("hellaswag", "despace")], "hsae": [("hellaswag", "despace"), ("arc_easy", "despace")], "both": [(t, "despaceall") for t in T4]}
seeds = lambda a: [f"{a}_s777", f"{a}_s778", f"{a}_s779"] if a == "aunet_snap" else [a, f"{a}_s778", f"{a}_s779"]
DR = {}
def dr(r):
    if r not in DR: DR[r] = json.load(open(f"{od(r)}/despace/{r}/results.json"))["results"]
    return DR[r]
g = lambda r, t, v: np.array(dr(r)[f"despace_mc_{t}_{v}"]["bits"][M[t]], float)
def niah(r):
    d = collections.defaultdict(list)
    for l in open(f"{od(r)}/niah/{r}.items.jsonl"):
        x = json.loads(l); d[x["cell"]].append(x["exact"])
    per = collections.defaultdict(list)
    for c, v in d.items(): per[c.split("/")[0]].append(100 * np.mean(v))
    return float(np.mean([np.mean(v) for v in per.values()])), {k: float(np.mean(v)) for k, v in per.items()}
drop = lambda r, idx, k: float(np.mean([100 * (g(r, t, v)[idx[t]].mean() - g(r, t, "clean")[idx[t]].mean()) for t, v in K[k]]))
ROWS = [("OnlineBPE (Llama 3, 128K)", ["rg_snapshot_repro"]), ("boundary +1", ["rg_off1"]), ("boundary +2", ["rg_off2"]),
        ("BPE vocab: Llama 3 32K / GPT-4o", ["rg_llama3_V32k", "rg_o200k"]),
        ("non-BPE: Fixed Pattern / N-gram / LZW", ["stride4p57", "rg_randtrie_mcr", "rg_lzw"]),
        ("AUNet (whitespace)", ["aunet_snap"]), ("AUNet + fixed cap 9 B", ["aunet_bcap9"]), ("AUNet + regex cap 8", ["aunet_wcap8"])]
SINGLE = [("GPT-2 (50K)", "rg_gpt2"), ("Qwen3 (152K)", "rg_qwen2"), ("LZ78 vocab", "rg_lz78"), ("AUNet + fixed cap 10 B", "aunet_bcap10"),
          ("AUNet + regex cap 9", "aunet_wcap9"), ("AUNet† (07-09 code)", "lb_aunet_100M")]
BASE = "rg_snapshot_repro"
rng = np.random.default_rng(0); n = {t: len(g(BASE, t, "clean")) for t in T4}
I = [{t: rng.integers(0, n[t], n[t]) for t in T4} for _ in range(2000)]; F = {t: slice(None) for t in T4}
# group value for seed index s = mean over arms of that seed's run
def gval(arms, s, idx, k): return float(np.mean([drop(seeds(a)[s], idx, k) for a in arms]))
out = {"rows": [], "single": []}
for label, arms in ROWS:
    row = {"label": label, "arms": arms}
    for k in K:
        per = [gval(arms, s, F, k) for s in range(3)]
        row[k] = {"seeds": per, "mean": st.mean(per), "sd": st.stdev(per)}
        if arms != [BASE]:
            dper = [p - drop(seeds(BASE)[s], F, k) for s, p in enumerate(per)]
            bs = [np.mean([gval(arms, s, i, k) - drop(seeds(BASE)[s], i, k) for s in range(3)]) for i in I]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            row[k]["delta"] = {"per_seed": dper, "mean": float(np.mean(dper)), "ci": [float(lo), float(hi)],
                               "same_sign": max(sum(x > 0 for x in dper), sum(x < 0 for x in dper))}
    nm = [[niah(seeds(a)[s])[0] for a in arms] for s in range(3)]; per = [float(np.mean(x)) for x in nm]
    row["niah"] = {"seeds": per, "mean": st.mean(per), "sd": st.stdev(per)}
    out["rows"].append(row)
for label, a in SINGLE:
    if not os.path.exists(f"{od(a)}/despace/{a}/results.json"): continue
    r = {"label": label, "run": a}
    for k in K:
        v = drop(a, F, k); bs = [drop(a, i, k) - drop(BASE, i, k) for i in I]; lo, hi = np.percentile(bs, [2.5, 97.5])
        r[k] = {"value": v, "delta_vs_base_s777": v - drop(BASE, F, k), "ci": [float(lo), float(hi)]}
    r["niah"] = niah(a)[0]; out["single"].append(r)
json.dump(out, open("despace_cap_seeds.json", "w"), indent=1)
print(json.dumps(out))

# ---- per-seed paired delta with its own item-bootstrap CI (seed s vs OnlineBPE seed s), and sd of the per-seed deltas
for row, (label, arms) in zip(out["rows"], ROWS):
    if arms == [BASE]: continue
    for k in K:
        ps = []
        for s in range(3):
            v = gval(arms, s, F, k) - drop(seeds(BASE)[s], F, k)
            bs = [gval(arms, s, i, k) - drop(seeds(BASE)[s], i, k) for i in I]; lo, hi = np.percentile(bs, [2.5, 97.5])
            ps.append({"delta": v, "ci": [float(lo), float(hi)], "sig": bool(hi < 0 or lo > 0)})
        row[k]["delta"]["per_seed_ci"] = ps
        row[k]["delta"]["sd"] = float(st.stdev([p["delta"] for p in ps]))
json.dump(out, open("despace_cap_seeds.json", "w"), indent=1)
print("PERSEED", json.dumps({r["label"]: {k: [(round(p["delta"], 1), round(p["ci"][0], 1), round(p["ci"][1], 1)) for p in r[k]["delta"]["per_seed_ci"]] + [round(r[k]["delta"]["sd"], 1)] for k in K} for r in out["rows"] if "delta" in r["hs"]}, ensure_ascii=False))
