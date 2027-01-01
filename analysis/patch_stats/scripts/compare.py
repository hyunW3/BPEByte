"""Noise/Typo patch statistics: paper Table 4 (export_texts.py --pert_limit 400) vs the same texts at the
Clean item limit (2,000 per task, every variant). Writes reports/patch_stats_pert2000/compare.{md,json}."""
import json
from pathlib import Path
import numpy as np
R = Path("/path/to/workspace/AUNet/reports")
NEW = R / "patch_stats_pert2000"
MODELS = ("llama", "aunet", "bpebyte", "blt", "blt_t16094", "hnet")
NAME = {"llama": "Transformer", "aunet": "AUNet", "bpebyte": "BPEByte", "blt": "BLT (θ=1.34)",
        "blt_t16094": "BLT (θ=1.61)", "hnet": "H-Net"}
ROB5 = ("hellaswag", "arc_easy", "arc_challenge", "piqa", "boolq")


def pool(path, g):
    B = json.load(open(path))["benches"]; h, N = {}, 0
    for t in ROB5:
        e = B[f"{g}/{t}"]; N += e["n_items"]
        for L, c in e["hist"].items(): h[int(L)] = h.get(int(L), 0) + c
    L = np.array(sorted(h)); C = np.array([h[l] for l in L]); M = C.sum()
    mu = (L * C).sum() / M; sd = np.sqrt(((L - mu) ** 2 * C).sum() / M)
    cdf = np.cumsum(C) / M; q = lambda p: int(L[np.searchsorted(cdf, p)])
    return dict(n=int(N), mean=mu, std=sd, median=q(.5), p95=q(.95), max=int(L[-1]), frac1=C[L == 1].sum() / M)


res = {}
for m in MODELS:
    res[m] = {}
    for g in ("noise", "typo"):
        res[m][g] = {"pert400": pool(R / f"patch_stats/hist_{m}.json", g), "pert2000": pool(NEW / f"hist_{m}.json", g)}
    res[m]["clean"] = pool(R / f"patch_stats/hist_{m}.json", "downstream")
json.dump(res, open(NEW / "compare.json", "w"), indent=1, default=float)
fmt = lambda s: f"{s['mean']:.2f} ± {s['std']:.2f} ({s['p95']})"
out = ["# Noise/Typo patch statistics: 400 vs 2,000 items per variant", "",
       "mean ± std (P95), bytes/patch. 400 = paper Table 4 (export_texts.py --pert_limit 400); 2000 = same limit as Clean.", ""]
for g in ("noise", "typo"):
    out += [f"## {g.capitalize()}", "", "| model | 400/variant | 2000/variant | Δ mean | items 400 → 2000 | 1-byte % 400 → 2000 |",
            "|---|---|---|---:|---|---|"]
    for m in MODELS:
        a, b = res[m][g]["pert400"], res[m][g]["pert2000"]
        out.append(f"| {NAME[m]} | {fmt(a)} | {fmt(b)} | {b['mean'] - a['mean']:+.2f} | {a['n']:,} → {b['n']:,} | "
                   f"{100 * a['frac1']:.1f} → {100 * b['frac1']:.1f} |")
    out.append("")
chk = all(res[m][g]["pert2000"]["mean"] <= res[m]["clean"]["mean"] for m in MODELS if m != "aunet" for g in ("noise", "typo"))
out.append(f"Claim check (every model except AUNet stays at or below its Clean mean on Noise/Typo, 2000 items): {chk}")
(NEW / "compare.md").write_text("\n".join(out) + "\n"); print("\n".join(out))
