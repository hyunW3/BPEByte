"""Job list for the H-Net / BLT batched-decode sweep (same workloads, B grid and rep-major order as
lingua batched-decode apps/aunet/bench/batched/sweep/make_jobs.py). line = tag<TAB>model<TAB>args"""
import sys
R = int(sys.argv[1]) if len(sys.argv) > 1 else 5
W = {"w1": dict(pb=3839, steps=256, stride=8192, Bs=[1, 2, 4, 8, 16, 32, 64]),
     "w2": dict(pb=511, steps=512, stride=5120, Bs=[1, 2, 4, 8, 16, 32, 64, 96])}
MODELS = {"hnet": ("hnet", ""), "blt134": ("blt", "threshold=1.335442066192627"), "blt161": ("blt", "threshold=1.6093749")}
jobs = []
for wn, Bs in (("w1", (8, 32)), ("w2", (64, 96))):
    for B in Bs:
        for m, (fam, extra) in MODELS.items():
            w = W[wn]
            jobs.append((f"check_{m}_{wn}_B{B}", fam, f"{extra} B={B} prompt_bytes={w['pb']} stride={w['stride']} "
                                                       f"steps={w['steps']} n_batches=1 check=1 timing=0"))
for r in range(1, R + 1):
    for wn, w in W.items():
        for B in w["Bs"]:
            for m, (fam, extra) in MODELS.items():
                jobs.append((f"{m}_{wn}_B{B}_rep{r}", fam,
                             f"{extra} B={B} prompt_bytes={w['pb']} stride={w['stride']} steps={w['steps']} n_batches=3"))
for t, f, a in jobs:
    print(f"{t}\t{f}\t{a}")
