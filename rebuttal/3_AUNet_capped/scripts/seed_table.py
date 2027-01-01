"""100M trained-cap comparison over seeds (777/778/779). Per seed: B/patch, HS ctx-only despace drop, Despace both (4-task,
signed) drop, S-NIAH mean, held-out BPB. Paired Delta vs OnlineBPE of the SAME seed (item bootstrap B=2000 seed 0 per seed),
summarised as seed mean and per-seed values; * per seed when its CI excludes 0.
seed 777: rg_snapshot_repro / aunet_snap_s777 / aunet_bcap9 / aunet_wcap8 ; s778/s779: <arm>_s778/_s779."""
import json, os, collections, numpy as np
T4 = ("hellaswag", "arc_easy", "arc_challenge", "piqa"); M = {t: ("acc" if t == "piqa" else "acc_norm") for t in T4}
COND = [("OnlineBPE (Llama 3, 128K)", "rg_snapshot_repro"), ("AUNet (snapshot code, no cap)", "aunet_snap"),
        ("AUNet + fixed cap 9 B", "aunet_bcap9"), ("AUNet + regex cap 8 chars", "aunet_wcap8")]
def run(base, s):
    if base == "aunet_snap": return f"aunet_snap_s{s}"
    return base if s == 777 else f"{base}_s{s}"
def ok(r): return all(os.path.exists(p) for p in (f"out/despace/{r}/results.json", f"out/niah/{r}.items.jsonl", f"out/heldout/{r}.jsonl"))
cache = {}
def bits(r, t, v):
    if r not in cache: cache[r] = json.load(open(f"out/despace/{r}/results.json"))["results"]
    return np.array(cache[r][f"despace_mc_{t}_{v}"]["bits"][M[t]], float)
K = {"hs": [("hellaswag", "despace")], "both": [(t, "despaceall") for t in T4]}
drop = lambda r, idx, k: np.mean([100 * (bits(r, t, v)[idx[t]].mean() - bits(r, t, "clean")[idx[t]].mean()) for t, v in K[k]])
def niah(r):
    d = collections.defaultdict(list)
    for l in open(f"out/niah/{r}.items.jsonl"):
        x = json.loads(l); d[x["cell"]].append(x["exact"])
    per = collections.defaultdict(list)
    for c, v in d.items(): per[c.split("/")[0]].append(100 * np.mean(v))
    return float(np.mean([np.mean(v) for v in per.values()])), {k: float(np.mean(v)) for k, v in per.items()}
ho = lambda r: json.loads(open(f"out/heldout/{r}.jsonl").readline())
rng = np.random.default_rng(0)
n = {t: len(bits("rg_snapshot_repro", t, "clean")) for t in T4}
I = [{t: rng.integers(0, n[t], n[t]) for t in T4} for _ in range(2000)]; F = {t: slice(None) for t in T4}
res = {}
for label, base in COND:
    rows = []
    for s in (777, 778, 779):
        r = run(base, s); b = run("rg_snapshot_repro", s)
        if not ok(r): continue
        h = ho(r); na, nt = niah(r)
        row = {"seed": s, "run": r, "bpatch": h["bytes_per_patch"], "bpb": h["bpb"], "niah": na, "s3": nt.get("sniah3"),
               "hs": drop(r, F, "hs"), "both": drop(r, F, "both")}
        if base != "rg_snapshot_repro" and ok(b):
            for k in ("hs", "both"):
                d = np.array([drop(r, i, k) - drop(b, i, k) for i in I]); lo, hi = np.percentile(d, [2.5, 97.5])
                row[f"d_{k}"] = (row[k] - drop(b, F, k), lo, hi)
            row["d_niah"] = row["niah"] - niah(b)[0]; row["d_bpb"] = row["bpb"] - ho(b)["bpb"]
        rows.append(row)
    res[label] = rows
json.dump(res, open("seed_table.json", "w"), indent=1, default=float)
ms = lambda xs, nd=1: (f"{np.mean(xs):.{nd}f} ± {np.std(xs, ddof=1):.{nd}f}" if len(xs) > 1 else f"{xs[0]:.{nd}f}") if xs else "--"
print("| Condition | seed | B/patch | HS context-only despace | Δ vs OnlineBPE (per seed) | Despace both (4 tasks) | Δ vs OnlineBPE (per seed) | S-NIAH | S-NIAH-3 (UUID) | held-out BPB |")
print("|---|---|---:|---:|---|---:|---|---:|---:|---:|")
for label, rows in res.items():
    seeds = "/".join(str(r["seed"])[-1] for r in rows)
    def dd(k):
        xs = [r[f"d_{k}"] for r in rows if f"d_{k}" in r]
        if not xs: return "—"
        return f"{np.mean([x[0] for x in xs]):+.1f} (" + " / ".join(f"{x[0]:+.1f}" + ("*" if x[1] > 0 or x[2] < 0 else "") for x in xs) + ")"
    print(f"| {label} | {len(rows)} (7{seeds.replace('/', '/7')}) | {ms([r['bpatch'] for r in rows], 2)} | {ms([r['hs'] for r in rows])} | {dd('hs')} | "
          f"{ms([r['both'] for r in rows])} | {dd('both')} | {ms([r['niah'] for r in rows])} | {ms([r['s3'] for r in rows])} | {ms([r['bpb'] for r in rows], 4)} |")
