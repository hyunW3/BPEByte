"""Table 4 over seeds 777/778/779: B/patch, held-out BPB, HS / ARC-E / PIQA (acc_norm), Avg, and the paired delta
vs OnlineBPE of the same seed, from eval_clean.sh outputs (<ci>/heldout/<run>.jsonl, <ci>/eval/<run>/results.json).
  python table4_seeds.py [<ci dir>]   -> table4_seeds.json"""
import json, sys, statistics as st
S = sys.argv[1] if len(sys.argv) > 1 else "/path/to/workspace/ablation/ci"
ARMS = [("rg_snapshot_repro", "OnlineBPE"), ("rg_off1", "boundary +1"), ("rg_off2", "boundary +2"), ("stride4p57", "Fixed Pattern"),
        ("rg_llama3_V32k", "Llama 3 (32K)"), ("rg_o200k", "GPT-4o (200K)"), ("rg_randtrie_mcr", "N-gram vocab"), ("rg_lzw", "LZW vocab"),
        ("aunet_snap", "AUNet (whitespace, snapshot)")]
def runs(a):
    return [f"{a}_s777", f"{a}_s778", f"{a}_s779"] if a == "aunet_snap" else [a, f"{a}_s778", f"{a}_s779"]
def get(r):
    h = json.loads(open(f"{S}/heldout/{r}.jsonl").readline())
    res = json.load(open(f"{S}/eval/{r}/results.json"))["results"]
    v = {"bpp": h["bytes_per_patch"], "bpb": h["bpb"]}
    for t, k in (("hellaswag", "hs"), ("arc_easy", "arce"), ("piqa", "piqa")):
        v[k] = 100 * res[t]["acc_norm,none"]
    v["avg"] = (v["hs"] + v["arce"] + v["piqa"]) / 3
    return v
D = {a: [get(r) for r in runs(a)] for a, _ in ARMS}
K = ["bpp", "bpb", "hs", "arce", "piqa", "avg"]
out = {}
for a, lab in ARMS:
    row = {"label": lab, "runs": runs(a)}
    for k in K:
        xs = [d[k] for d in D[a]]
        row[k] = {"seeds": xs, "mean": st.mean(xs), "sd": st.stdev(xs)}
        if a != "rg_snapshot_repro":
            dl = [x - y for x, y in zip(xs, [d[k] for d in D["rg_snapshot_repro"]])]
            row[k]["delta"] = {"per_seed": dl, "mean": st.mean(dl), "same_sign": max(sum(x > 0 for x in dl), sum(x < 0 for x in dl))}
    out[a] = row
json.dump(out, open("table4_seeds.json", "w"), indent=1)
print(json.dumps(out))
