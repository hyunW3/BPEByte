"""Paper figure (sec:parsing_comparison), sized for 0.5\\columnwidth in ACL (7.7cm column -> 1.52in):
AUNet vs BPEByte patch-length distribution, Clean | Despace side by side, power-of-two length bins.
Drawn at print size so every font size below is the printed size.
  python plot_paper_hist.py --out <paper>/figures/src/patch_hist_aunet_bpebyte.pdf"""
import argparse, json
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = Path("/path/to/workspace/AUNet/reports")
ROB5 = ("hellaswag", "arc_easy", "arc_challenge", "piqa", "boolq")
MODELS = [("aunet", "AUNet", "#eb6834"), ("bpebyte", "BPEByte", "#2a78d6")]
CONDS = [("Clean", "downstream"), ("Despace", "despace")]
EDGES = [1, 2, 4, 8, 16, 32, 64]                 # bin k = (EDGES[k-1], EDGES[k]], last bin > 64
LABELS = ["1", "2", "3-4", "5-8", "9-16", "17-32", "33-64", ">64"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
W_IN = 7.7 / 2.54 / 2                            # 0.5\columnwidth


def load(m, g):
    d = json.load(open(R / f"patch_stats/hist_{m}.json"))["benches"]; h = {}
    for t in ROB5:
        for L, c in d[f"{g}/{t}"]["hist"].items(): h[int(L)] = h.get(int(L), 0) + c
    return h


def binned(h):
    M = sum(h.values()); out = np.zeros(len(LABELS))
    for L, c in h.items():
        out[next((k for k, e in enumerate(EDGES) if L <= e), len(EDGES))] += c
    return out / M * 100


def stats(h):
    L = np.array(sorted(h)); C = np.array([h[l] for l in L]); M = C.sum()
    cdf = np.cumsum(C) / M
    return (L * C).sum() / M, int(L[np.searchsorted(cdf, .95)])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    plt.rcParams.update({"font.size": 5.0, "font.family": "DejaVu Sans", "pdf.fonttype": 42,
                         "axes.edgecolor": INK2, "axes.linewidth": 0.4, "xtick.color": INK2, "ytick.color": INK2,
                         "xtick.major.width": 0.4, "ytick.major.width": 0.4, "axes.labelcolor": INK})
    fig, axs = plt.subplots(1, 2, figsize=(W_IN, 1.25), sharey=True)      # Clean | Despace side by side
    x = np.arange(len(LABELS)); bw = 0.42
    for ax, (cname, g) in zip(axs, CONDS):
        mus, p95s = [], []
        for k, (m, mname, col) in enumerate(MODELS):
            h = load(m, g)
            ax.bar(x + (k - 0.5) * bw, binned(h), width=bw * 0.95, color=col, linewidth=0, label=mname)
            mu, p95 = stats(h); mus.append(f"{mu:.2f}"); p95s.append(str(p95))
        ax.text(0.98, 0.97, f"mean {' / '.join(mus)}\nP95 {' / '.join(p95s)}", transform=ax.transAxes,
                ha="right", va="top", fontsize=4.6, color=INK, linespacing=1.2)
        ax.set_title(cname, fontsize=5.8, fontweight="bold", color=INK, pad=1.5)
        ax.set_ylim(0, 85); ax.set_yticks([0, 25, 50, 75])
        ax.grid(axis="y", color=GRID, lw=0.3); ax.set_axisbelow(True)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        ax.tick_params(length=1.2, pad=0.8)
        ax.set_xticks(x); ax.set_xticklabels(LABELS, fontsize=4.3, rotation=90)
        ax.set_xlim(-0.6, len(LABELS) - 0.4)
    axs[0].set_ylabel("% patches", fontsize=5.0, labelpad=1)
    fig.supxlabel("patch length (bytes)", fontsize=5.0, y=0.0)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, fontsize=5.0,
               handlelength=0.8, handletextpad=0.3, columnspacing=0.9, bbox_to_anchor=(0.55, 1.01))
    fig.tight_layout(pad=0.1, w_pad=0.3, rect=(0, 0.02, 1, 0.91))
    fig.savefig(a.out); fig.savefig(R / "patch_stats_conditions/figs/paper_hist_halfcol.png", dpi=500)
    print(a.out, f"{W_IN:.3f}in wide")


if __name__ == "__main__":
    main()
