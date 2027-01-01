"""Paper figure (sec:parsing_comparison): AUNet vs BPEByte patch-length histograms on Clean / Despace.
Drawn at its print width (4.7in = 0.75\\textwidth in ACL) so font sizes are print sizes."""
import json
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = Path("/path/to/workspace/AUNet/reports")
OUT = Path("/path/to/workspace/AUNet/paper/figures/src/patch_hist_aunet_bpebyte.pdf")
ROB5 = ("hellaswag", "arc_easy", "arc_challenge", "piqa", "boolq")
ROWS = [("aunet", "AUNet", "#eb6834", "#f5b597"), ("bpebyte", "BPEByte (ours)", "#2a78d6", "#86b6ef")]
COLS = [("Clean", "old", [f"downstream/{t}" for t in ROB5]),
        ("Despace", "old", [f"despace/{t}" for t in ROB5])]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
XMAX = 48
plt.rcParams.update({"font.size": 7.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "font.family": "DejaVu Sans", "pdf.fonttype": 42,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
fig, axs = plt.subplots(2, 2, figsize=(4.7, 3.3), sharex=True)
for i, (m, mname, col, col_tail) in enumerate(ROWS):
    src = {"old": json.load(open(R / f"patch_stats/hist_{m}.json"))["benches"],
           "new": json.load(open(R / f"patch_stats_conditions/hist_{m}.json"))["benches"]}
    for j, (c, s, keys) in enumerate(COLS):
        ax = axs[i, j]; h = {}
        for k in keys:
            for L, n in src[s][k]["hist"].items(): h[int(L)] = h.get(int(L), 0) + n
        L = np.array(sorted(h)); C = np.array([h[l] for l in L]); M = C.sum()
        mean = (L * C).sum() / M; sd = np.sqrt(((L - mean) ** 2 * C).sum() / M)
        cdf = np.cumsum(C) / M; q = lambda p: int(L[np.searchsorted(cdf, p)])
        x = np.arange(1, XMAX + 1); y = np.array([h.get(int(v), 0) for v in x]) / M * 100
        tail = C[L > XMAX].sum() / M * 100
        ax.bar(x, y, width=0.92, color=col, linewidth=0)
        if tail >= 0.05:
            ax.bar(XMAX + 2.2, tail, width=2.0, color=col_tail, linewidth=0)
            ax.annotate(f">{XMAX}B\n{tail:.1f}%", (XMAX + 2.2, tail), xytext=(0, 2), textcoords="offset points",
                        ha="center", va="bottom", fontsize=6.5, color=INK2, linespacing=1.0)
        for v, ls in ((mean, "-"), (q(.5), "--"), (q(.95), ":")):
            if v <= XMAX: ax.axvline(v, color=INK, ls=ls, lw=0.9)
        ax.text(0.97, 0.94, f"mean {mean:.2f} ± {sd:.2f}\nmedian {q(.5)}   P95 {q(.95)}",
                transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color=INK, linespacing=1.3,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=GRID, lw=0.6))
        ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        ax.set_xlim(0, XMAX + 4.0); ax.set_ylim(0, max(y.max(), tail) * 1.45)
        ax.set_xticks([1, 8, 16, 24, 32, 40, 48]); ax.tick_params(length=2, pad=1.5)
        if i == 0: ax.set_title(c, fontsize=9, color=INK, fontweight="bold", pad=3)
        if j == 0: ax.set_ylabel(f"{mname}\n% of patches", fontsize=8)
        if i == 1: ax.set_xlabel("patch length (bytes)", fontsize=7.5, labelpad=1)
from matplotlib.lines import Line2D
fig.legend([Line2D([], [], color=INK, ls=ls, lw=0.9) for ls in ("-", "--", ":")], ["mean", "median", "P95"],
           loc="lower center", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 0.0), handlelength=2.2)
fig.tight_layout(pad=0.3, h_pad=0.6, w_pad=0.8, rect=(0, 0.06, 1, 1))
fig.savefig(OUT); fig.savefig(R / "patch_stats_conditions/figs/paper_hist_aunet_bpebyte.png", dpi=200); print(OUT)
