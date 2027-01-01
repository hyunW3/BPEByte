"""Job list for the batched-decode sweep (one fresh process per line; rep-major so the five repetitions
of a configuration run at different times / on different GPUs, as in the paper's latency CI).

line = tag<TAB>bench_batched.py args
"""
import sys

R = int(sys.argv[1]) if len(sys.argv) > 1 else 5
W = {  # workload: prompt bytes, byte-model steps, Transformer steps (tokens covering the same bytes), stride
    "w1": dict(pb=3839, hs=256, ls=57, stride=8192, Bs=[1, 2, 4, 8, 16, 32, 64]),
    "w2": dict(pb=511, hs=512, ls=134, stride=5120, Bs=[1, 2, 4, 8, 16, 32, 64, 96]),  # 128: illegal memory access in the generator prefill after capture (open)
}
MODELS = {  # name -> family args
    "bpebyte": "family=bpebyte",
    "aunetoff": "family=aunet aunet_boundary=official",
    "aunetwin": "family=aunet aunet_boundary=window",
    "llama": "family=llama",
}
jobs = []
# correctness first (no timing): batched vs batch-1 / permutation / bucket padding at B=8 and 32, W1
for wn, Bs in (("w1", (8, 32)), ("w2", (64, 96))):
    for B in Bs:
        for m in ("bpebyte", "aunetwin", "llama"):
            w = W[wn]
            steps = w["ls"] if m == "llama" else w["hs"]
            jobs.append((f"check_{m}_{wn}_B{B}", f"{MODELS[m]} B={B} prompt_bytes={w['pb']} stride={w['stride']} "
                                                 f"steps={steps} n_batches=1 check=1 timing=0"))
for r in range(1, R + 1):
    for wn, w in W.items():
        for B in w["Bs"]:
            for m, fa in MODELS.items():
                steps = w["ls"] if m == "llama" else w["hs"]
                jobs.append((f"{m}_{wn}_B{B}_rep{r}",
                             f"{fa} B={B} prompt_bytes={w['pb']} stride={w['stride']} steps={steps} n_batches=3"))
        if wn == "w1":   # dense lock-step trunk (cost of running the trunk on every row)
            for B in w["Bs"][1:]:
                jobs.append((f"bpebytedense_{wn}_B{B}_rep{r}",
                             f"family=bpebyte bucket=dense B={B} prompt_bytes={w['pb']} stride={w['stride']} "
                             f"steps={w['hs']} n_batches=3"))
for t, a in jobs:
    print(f"{t}\t{a}")
