"""Paper figure fig:patch_hist (sec:parsing_comparison): patch-length distributions and the accuracy that goes with
them, merging the former fig:patch_hist_aunet_bpebyte (Clean | Despace) and fig:patch_hist_blt_bpebyte (Clean | Leet |
S-NIAH-1; Leet dropped 2026-10-07, its statistics stay in tab:patch_stats / tab:patch_dist).

  top    AUNet vs BPEByte : Clean | Despace   (robustness suite, 4 tasks: HS / ARC-E / ARC-C / PIQA)
  bottom BLT   vs BPEByte : Clean | S-NIAH-1  (4k cell only, 250 items, the 4k row of tab:blt_sniah_patches;
                                               2026-10-12 -- formerly the 2k and 4k cells pooled)

y = share of input BYTES per length bin (a few multi-kilobyte BLT patches cover most of the S-NIAH-1 haystack, which a
share-of-patches axis hides). Each panel lists per model the mean / P95 patch length (bytes) and the accuracy on those
inputs: 4-task mean accuracy (acc_norm; PIQA acc) from the Despace runs of tab:robustness_detail (clean -> despaced,
change in parentheses = the Despace column of tab:main_robust), and S-NIAH-1 exact recall at 4k (tab:sniah_full).
Despace histograms are pooled over the same 4 tasks as the text (AUNet 18.83 B, 35.9% of patches > 16 B); the old
plot_paper_hist_wide.py pooled BoolQ too (18.86 B, 36.3%).

  python3 reports/parsing_limitations/scripts/plot_patch_hist_perf.py --out paper/figures/src/patch_hist_parsing.pdf
The S-NIAH-1 histogram is cached in reports/patch_stats_conditions/figs/sniah1_4k_hist.json; when it is missing, measure it
first (CPU, ~10 min; 512-byte entropy window, fp32, as plot_blt_hist.py):
  source scripts/probes/patch_stats/env.sh; BLT_DEVICE=cpu lingua/.venv/bin/python <this script> --out ...
"""
import argparse, json, statistics as st, sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Patch

L = Path("/path/to/workspace/AUNet")
T4 = ("hellaswag", "arc_easy", "arc_challenge", "piqa")
EDGES = [1, 2, 4, 8, 16, 64, 512]            # bin k = (EDGES[k-1], EDGES[k]], last bin > 512
LABELS = ["1", "2", "3-4", "5-8", "9-16", "17-64", "65-512", ">512"]
COL = {"aunet": "#eb6834", "bpebyte": "#2a78d6", "blt": "#c2185b"}
NAME = {"aunet": "AUNet", "bpebyte": "BPEByte", "blt": "BLT"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
W_IN = 7.7 / 2.54                            # ACL \columnwidth


def pooled(m, cond):
    d = json.load(open(L / f"reports/patch_stats/hist_{m}.json"))["benches"]; h = {}
    for t in T4:
        for k, c in d[f"{cond}/{t}"]["hist"].items(): h[int(k)] = h.get(int(k), 0) + c
    return h


def sniah1():
    f = L / "reports/patch_stats_conditions/figs/sniah1_4k_hist.json"  # S-NIAH-1 4k cell only (2026-10-12)
    if not f.exists():                       # same measurement as plot_blt_hist.py::sniah_hists, 4k cell only
        sys.path.insert(0, str(L / "scripts/probes/patch_stats")); sys.path.insert(0, str(L / "scripts/probes"))
        import torch
        from measure_blt import load_patcher, entropies, byte_starts, BOS, OFFSET
        from patch_common import lengths_from_starts
        from compression_stability import build_parser
        patcher, thr = load_patcher(torch.float32); bpe = build_parser("bpebyte")
        H = {"blt": {}, "bpebyte": {}}
        for l in open(L / "reports/niah/sniah123_n250_final_pairs.jsonl"):
            q = json.loads(l)
            if q["cell"] != "sniah1/4096": continue
            text = q["prompt"] + " " + q["values"][0]; b = text.encode(); n = len(b)
            e = entropies(patcher, [[BOS] + [x + OFFSET for x in b]], window=512)[0]
            for m, lens in (("blt", lengths_from_starts(byte_starts(e, n, thr), n)),
                            ("bpebyte", lengths_from_starts(bpe(text), n))):
                for x in lens: H[m][x] = H[m].get(x, 0) + 1
        json.dump(H, open(f, "w"))
    return {m: {int(k): v for k, v in h.items()} for m, h in json.load(open(f)).items()}


def accuracy():
    """4-task clean / despaced accuracy (%) from the generator of tab:robustness_detail; S-NIAH-1 recall (%)."""
    sys.path.insert(0, str(L / "scripts/probes"))
    import paper_robustness_tables as P
    R = P.load_results(); A = {}
    for m in ("aunet", "bpebyte", "blt"):
        cs = [P.cell(R[m], t, "despace") for t in T4]
        A[m] = {"clean": st.mean(c for c, _ in cs), "despace": st.mean(p for _, p in cs)}
    sn = json.load(open(L / "reports/niah/final/sniah_summary.json"))["per_cell"]
    for m, k in (("bpebyte", "BPEByte (ours)"), ("blt", "BLT ($\\theta$=1.34)")):
        A[m]["sniah1"] = 100 * sn[k]["sniah1"][3]                     # 4k (cells: 0.5k, 1k, 2k, 4k)
    return A


def byte_share(h):
    T = sum(l * c for l, c in h.items()); out = np.zeros(len(LABELS))
    for l, c in h.items():
        out[next((k for k, e in enumerate(EDGES) if l <= e), len(EDGES))] += l * c
    return out / T * 100


def mean_p95(h):
    Ls = np.array(sorted(h)); C = np.array([h[l] for l in Ls]); cdf = np.cumsum(C) / C.sum()
    return (Ls * C).sum() / C.sum(), int(Ls[np.searchsorted(cdf, .95)])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--png")
    a = ap.parse_args()
    A = accuracy(); sn = sniah1()
    acc = lambda m, c: f"{A[m][c]:.1f}" if c == "clean" else f"{A[m][c]:.1f} ({A[m][c] - A[m]['clean']:+.1f})".replace("-", "\u2212")
    rec = lambda m: "{:.3g}".format(A[m]["sniah1"])
    # (title, models, hists, metric header, per-model metric, text anchor)
    panels = [
        ("Clean", ("aunet", "bpebyte"), {m: pooled(m, "downstream") for m in ("aunet", "bpebyte")},
         "acc", {m: acc(m, "clean") for m in ("aunet", "bpebyte")}, "right"),
        ("Despace", ("aunet", "bpebyte"), {m: pooled(m, "despace") for m in ("aunet", "bpebyte")},
         "acc ($\\Delta$)", {m: acc(m, "despace") for m in ("aunet", "bpebyte")}, "right"),
        ("Clean", ("blt", "bpebyte"), {m: pooled(m, "downstream") for m in ("blt", "bpebyte")},
         "acc", {m: acc(m, "clean") for m in ("blt", "bpebyte")}, "right"),
        ("S-NIAH-1 (4k)", ("blt", "bpebyte"), sn,
         "recall", {m: rec(m) for m in ("blt", "bpebyte")}, "left"),
    ]
    plt.rcParams.update({"font.size": 6.5, "font.family": "DejaVu Sans", "pdf.fonttype": 42,
                         "axes.edgecolor": INK2, "axes.linewidth": 0.5, "xtick.color": INK2, "ytick.color": INK2,
                         "xtick.major.width": 0.5, "ytick.major.width": 0.5, "axes.labelcolor": INK})
    fig, axs = plt.subplots(2, 2, figsize=(W_IN, 2.75), sharey=True)
    axs = axs.ravel(); x = np.arange(len(LABELS)); bw = 0.4
    for i, (ax, (title, ms, H, head, met, side)) in enumerate(zip(axs, panels)):
        tx, ha = (0.98, "right") if side == "right" else (0.02, "left")
        ax.text(tx, 0.98, f"mean/P95   {head}", transform=ax.transAxes, ha=ha, va="top", fontsize=5.0, color=INK2)
        for k, m in enumerate(ms):
            ax.bar(x + (k - 0.5) * bw, byte_share(H[m]), width=bw * 0.9, color=COL[m], linewidth=0)
            mu, p95 = mean_p95(H[m])
            ax.text(tx, 0.98 - 0.1 * (k + 1), f"{NAME[m]} {mu:.2f}/{p95}   {met[m]}", transform=ax.transAxes,
                    ha=ha, va="top", fontsize=5.0, color=COL[m], fontweight="bold")
        ax.set_title(title, fontsize=7, fontweight="bold", color=INK, pad=2)
        ax.set_ylim(0, 140); ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis="y", color=GRID, lw=0.4); ax.set_axisbelow(True)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        ax.tick_params(length=1.5, pad=1)
        ax.set_xticks(x); ax.set_xticklabels(LABELS if i >= 2 else [], fontsize=5.6, rotation=90)
        ax.set_xlim(-0.6, len(LABELS) - 0.4)
    for ax in axs[::2]: ax.set_ylabel("% of bytes", fontsize=6.5, labelpad=1)
    fig.supxlabel("patch length (bytes)", fontsize=6.5, y=0.075)
    fig.legend([Patch(color=COL[m]) for m in ("aunet", "blt", "bpebyte")], ["AUNet", "BLT", "BPEByte (ours)"],
               loc="lower center", ncol=3, frameon=False, fontsize=6.5, handlelength=1.0, handletextpad=0.4,
               columnspacing=1.4, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(pad=0.15, w_pad=0.4, h_pad=0.5, rect=(0, 0.08, 1, 1))
    fig.savefig(a.out)
    if a.png: fig.savefig(a.png, dpi=400)
    for m in A: print(m, {k: (round(v, 2) if not isinstance(v, list) else v) for k, v in A[m].items()})
    print(a.out)


if __name__ == "__main__":
    main()
