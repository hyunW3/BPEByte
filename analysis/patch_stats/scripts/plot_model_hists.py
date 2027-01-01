"""One patch-length histogram figure per model (6 condition panels), from hist_*.json."""
import json, sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent))
R = Path("/path/to/workspace/AUNet/reports"); OUT = R / "patch_stats_conditions/figs"; OUT.mkdir(exist_ok=True)
MODELS = ("llama", "aunet", "bpebyte", "blt", "blt_t16094", "hnet")
NAME = {"llama": "Transformer (Llama-3 BPE)", "aunet": "AU-Net", "bpebyte": "BPEByte (ours)",
        "blt": "BLT (entropy θ=1.34, window 512)", "blt_t16094": "BLT (entropy θ=1.61, window 512)", "hnet": "H-Net (1-stage XL)"}
ROB5 = ("hellaswag", "arc_easy", "arc_challenge", "piqa", "boolq")
COND = [("Clean", "old", [f"downstream/{t}" for t in ROB5]), ("PBP", "new", [f"pbp/{t}" for t in ROB5]),
        ("Noise", "old", [f"noise/{t}" for t in ROB5]), ("Typo", "old", [f"typo/{t}" for t in ROB5]),
        ("Despace", "old", [f"despace/{t}" for t in ROB5]), ("Chinese", "new", ["zh/zh_wiki"])]
BAR, BAR_TAIL, INK, INK2, GRID, SURF = "#2a78d6", "#86b6ef", "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
XMAX = 64
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "font.family": "DejaVu Sans"})
for m in MODELS:
    src = {"old": json.load(open(R / f"patch_stats/hist_{m}.json"))["benches"],
           "new": json.load(open(R / f"patch_stats_conditions/hist_{m}.json"))["benches"]}
    fig, axs = plt.subplots(2, 3, figsize=(13, 6.4), sharex=True, facecolor=SURF)
    for ax, (c, s, keys) in zip(axs.flat, COND):
        h = {}
        for k in keys:
            for L, n in src[s][k]["hist"].items(): h[int(L)] = h.get(int(L), 0) + n
        L = np.array(sorted(h)); C = np.array([h[l] for l in L]); M = C.sum()
        mean = (L * C).sum() / M; sd = np.sqrt(((L - mean) ** 2 * C).sum() / M)
        cdf = np.cumsum(C) / M; q = lambda p: int(L[np.searchsorted(cdf, p)])
        x = np.arange(1, XMAX + 1); y = np.array([h.get(int(v), 0) for v in x]) / M * 100
        tail = C[L > XMAX].sum() / M * 100
        ax.set_facecolor(SURF)
        ax.bar(x, y, width=0.8, color=BAR, linewidth=0)
        if tail > 0:
            ax.bar(XMAX + 2, tail, width=1.6, color=BAR_TAIL, linewidth=0)
            ax.annotate(f">{XMAX}B\n" + (f"{tail:.1f}%" if tail >= 0.1 else f"n={C[L > XMAX].sum():,}"), (XMAX + 2, tail), xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7.5, color=INK2)
        for v, ls, lab in ((mean, "-", "mean"), (q(.5), "--", "median"), (q(.95), ":", "P95")):
            if v <= XMAX:                       # off-axis values stay in the stats box only
                ax.axvline(v, color=INK, ls=ls, lw=1.1)
        ax.set_title(c, loc="left", fontsize=11, color=INK, fontweight="bold")
        ax.text(0.98, 0.95, f"mean {mean:.2f} ± {sd:.2f}\nmedian {q(.5)}   P95 {q(.95)}\n"
                f"M = {M:,}   T/M = {mean:.2f}", transform=ax.transAxes, ha="right", va="top",
                fontsize=8.5, color=INK, linespacing=1.4,
                bbox=dict(boxstyle="round,pad=0.35", fc=SURF, ec=GRID))
        ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        ax.set_xlim(0, XMAX + 3.5); ax.set_ylim(0, max(y.max(), tail) * 1.18)
        ax.set_xticks([1, 8, 16, 24, 32, 40, 48, 56, 64])
    for ax in axs[1]: ax.set_xlabel("patch length (bytes)")
    for ax in axs[:, 0]: ax.set_ylabel("% of patches")
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], color=INK, ls=ls, lw=1.1) for ls in ("-", "--", ":")], ["mean", "median", "P95"],
               loc="upper right", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.99, 0.995))
    fig.suptitle(f"{NAME[m]} — patch-length distribution by condition", x=0.01, ha="left",
                 fontsize=13, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    p = OUT / f"hist_{m}.png"; fig.savefig(p, dpi=150, facecolor=SURF); plt.close(fig); print(p)
