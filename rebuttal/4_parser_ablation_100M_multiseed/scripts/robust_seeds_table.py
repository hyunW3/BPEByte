"""Per-run robustness axes (PBP / Noise / Typo / Despace |delta| means), clean accuracy and S-NIAH of the 100M runs
(robustness/run_robustness.sh outputs) -> robust_seeds_table.json.
  python robust_seeds_table.py <robustness OUT root> [<OUT root holding the seed-777 arms, if elsewhere>]"""
import os, sys, json, statistics as st
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "robustness"))
import agg_seed as A
R = sys.argv[1]; R777 = sys.argv[2] if len(sys.argv) > 2 else R
MISS777 = {"stride4p57", "rg_llama3_V32k", "rg_o200k", "rg_randtrie_mcr", "rg_lzw"}   # seed-777 arms scored in a separate output root
ROWS = ["rg_snapshot_repro", "rg_off1", "rg_off2", "stride4p57", "rg_llama3_V32k", "rg_o200k", "rg_randtrie_mcr", "rg_lzw",
        "aunet_snap", "aunet_wcap8", "aunet_bcap9"]
def runs(a): return [f"{a}_s777", f"{a}_s778", f"{a}_s779"] if a == "aunet_snap" else [a, f"{a}_s778", f"{a}_s779"]
out = {}
for a in ROWS:
    for r in runs(a):
        od = R777 if r in MISS777 else R
        d = A.load_arm(od, r)
        v = {k: A.value(d, k) for k in A.KEYS}
        v["niah_tasks"] = A.niah_tasks(d)
        try:   # A5000 held-out + full-set downstream (stages heldout / ds), only where measured (cap arms, aunet_snap)
            h = json.loads(open(f"{R}/heldout/{r}.jsonl").readline()); v["bpb_a5000"] = h["bpb"]; v["bpp_a5000"] = h["bytes_per_patch"]
            res = json.load(open(f"{R}/ds/{r}/results.json"))["results"]
            v["avg_a5000"] = 100 * sum(res[t]["acc_norm,none"] for t in ("hellaswag", "arc_easy", "piqa")) / 3
        except Exception:
            pass
        out[r] = v
json.dump(out, open("robust_seeds_table.json", "w"), indent=1)
print(json.dumps(out))
