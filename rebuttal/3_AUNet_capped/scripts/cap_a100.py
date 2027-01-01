"""Clean metrics of the AUNet cap arms (B/patch, held-out BPB, Avg = HS / ARC-E / PIQA acc_norm) over seeds, with per-seed
deltas vs OnlineBPE and vs AUNet, from eval_clean.sh outputs.   python cap_a100.py [<ci dir>]  -> cap_a100_seeds.json"""
import json, sys, statistics as st
S = sys.argv[1] if len(sys.argv) > 1 else "/path/to/workspace/ablation/ci"
def get(r):
    h = json.loads(open(f"{S}/heldout/{r}.jsonl").readline()); res = json.load(open(f"{S}/eval/{r}/results.json"))["results"]
    return {"bpp": h["bytes_per_patch"], "bpb": h["bpb"], "avg": 100 * sum(res[t]["acc_norm,none"] for t in ("hellaswag", "arc_easy", "piqa")) / 3}
G = {"OnlineBPE": ["rg_snapshot_repro", "rg_snapshot_repro_s778", "rg_snapshot_repro_s779"],
     "AUNet": ["aunet_snap_s777", "aunet_snap_s778", "aunet_snap_s779"],
     "bcap9": ["aunet_bcap9", "aunet_bcap9_s778", "aunet_bcap9_s779"], "wcap8": ["aunet_wcap8", "aunet_wcap8_s778", "aunet_wcap8_s779"],
     "bcap10": ["aunet_bcap10"], "wcap9": ["aunet_wcap9"]}
V = {g: [get(r) for r in rs] for g, rs in G.items()}
out = {}
for g, vs in V.items():
    row = {"runs": G[g]}
    for k in ("bpp", "bpb", "avg"):
        xs = [v[k] for v in vs]; row[k] = {"seeds": xs, "mean": st.mean(xs), "sd": st.stdev(xs) if len(xs) > 1 else None}
        for ref in ("OnlineBPE", "AUNet"):
            if g == ref: continue
            d = [x - y[k] for x, y in zip(xs, V[ref])]
            row[k][f"d_{ref}"] = {"per_seed": d, "mean": st.mean(d), "same_sign": max(sum(t > 0 for t in d), sum(t < 0 for t in d))}
    out[g] = row
json.dump(out, open("cap_a100_seeds.json", "w"), indent=1); print(json.dumps(out))
