"""Paper figure (sec:parsing_comparison, model-based parsing): BLT (released threshold, 512-byte entropy window) vs
BPEByte patch-length distributions, 2x2: top row Clean (robustness suite without BoolQ, i.e. 4 tasks; reports/patch_stats/hist_*.json downstream/*) |
Leet (both-region: context + every answer option, the four free-text-answer tasks; reports/patch_stats_both4
leet/*, 2026-10-06 -- formerly question-only over five tasks from reports/patch_stats_conditions/leet); bottom row S-NIAH-1 only (
reports/niah/sniah123_n250_final_pairs.jsonl, all 250 items of the sniah1/2048 and sniah1/4096 cells, as in tab:blt_sniah_patches;
2026-10-06 -- formerly S-NIAH-1/2/3 pooled, every 5th item) | legend. y = share of input BYTES
per length bin: a few multi-kilobyte BLT patches cover most of a repeated haystack, which a share-of-patches axis hides.
Drawn at print size for 0.5\\columnwidth, like plot_paper_hist.py.

  source scripts/probes/patch_stats/env.sh; BLT_DEVICE=cpu lingua/.venv/bin/python \\
      reports/patch_stats_conditions/scripts/plot_blt_hist.py --out paper/figures/src/patch_hist_blt_bpebyte.pdf
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

L = Path("/path/to/workspace/AUNet")
R = L / "reports/patch_stats_conditions"
ROB5 = ("hellaswag", "arc_easy", "arc_challenge", "piqa", "boolq")
FREE4 = ROB5[:4]                             # robustness suite: BoolQ dropped from every axis (Clean and Leet)
EDGES = [1, 2, 4, 8, 16, 64, 512]            # bin k = (EDGES[k-1], EDGES[k]], last bin > 512
LABELS = ["1", "2", "3-4", "5-8", "9-16", "17-64", "65-512", ">512"]
MODELS = [("blt", "BLT", "#c2185b"), ("bpebyte", "BPEByte", "#2a78d6")]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
W_IN = 7.7 / 2.54 / 2


def leet_hist(m):
    d = json.load(open(L / f"reports/patch_stats_both4/hist_{m}.json"))["benches"]; h = {}
    for t in FREE4:
        for k, c in d[f"leet/{t}"]["hist"].items(): h[int(k)] = h.get(int(k), 0) + c
    return h


def clean_hist(m):
    d = json.load(open(L / f"reports/patch_stats/hist_{m}.json"))["benches"]; h = {}
    for t in FREE4:                          # robustness suite without BoolQ (2026-10-06), like every other axis
        for k, c in d[f"downstream/{t}"]["hist"].items(): h[int(k)] = h.get(int(k), 0) + c
    return h


def rep_items():
    for l in open(L / "reports/niah/rep64/sniah_rep64_items.jsonl"):
        q = json.loads(l)
        if q["length"] in (2048, 4096) and int(q["key"].split("/")[-1]) % 5 == 0:
            yield q["prompt"] + " " + q["value"]


def sniah1_items():
    # 2026-10-06: S-NIAH-1 only (its repeated-noise haystack is where BLT over-merges; S-NIAH-2/3 essays stay short),
    # all 250 items of the 2k and 4k cells, i.e. the inputs of tab:blt_sniah_patches.
    for l in open(L / "reports/niah/sniah123_n250_final_pairs.jsonl"):
        q = json.loads(l)
        if q["cell"] in ("sniah1/2048", "sniah1/4096"):
            yield q["prompt"] + " " + q["values"][0]


def sniah_hists(items, cache):
    sys.path.insert(0, str(L / "scripts/probes/patch_stats")); sys.path.insert(0, str(L / "scripts/probes"))
    import torch
    from measure_blt import load_patcher, entropies, byte_starts, BOS, OFFSET
    from patch_common import lengths_from_starts
    from compression_stability import build_parser
    patcher, thr = load_patcher(torch.float32); bpe = build_parser("bpebyte")
    H = {"blt": {}, "bpebyte": {}}
    for text in items:
        b = text.encode(); n = len(b)
        e = entropies(patcher, [[BOS] + [x + OFFSET for x in b]], window=512)[0]
        for m, lens in (("blt", lengths_from_starts(byte_starts(e, n, thr), n)), ("bpebyte", lengths_from_starts(bpe(text), n))):
            for x in lens: H[m][x] = H[m].get(x, 0) + 1
    json.dump(H, open(R / f"figs/{cache}", "w"))
    return {m: {int(k): v for k, v in h.items()} for m, h in H.items()}


def cached_or(cache, items, use_cache):
    f = R / f"figs/{cache}"
    if use_cache and f.exists():
        return {m: {int(k): v for k, v in h.items()} for m, h in json.load(open(f)).items()}
    return sniah_hists(items, cache)


def byte_share(h):
    T = sum(L_ * c for L_, c in h.items()); out = np.zeros(len(LABELS))
    for L_, c in h.items():
        out[next((k for k, e in enumerate(EDGES) if L_ <= e), len(EDGES))] += L_ * c
    return out / T * 100


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
    ap.add_argument("--cached", action="store_true", help="reuse figs/sniah1_hist.json when present")
    a = ap.parse_args()
    # 2026-10-06: the repeated-haystack S-NIAH variant was removed from the paper; the bottom panel is S-NIAH-1 only.
    sn1 = cached_or("sniah1_hist.json", sniah1_items(), a.cached)
    panels = [("Clean", {m: clean_hist(m) for m, *_ in MODELS}), ("Leet", {m: leet_hist(m) for m, *_ in MODELS}),
              ("S-NIAH-1", sn1)]
    plt.rcParams.update({"font.size": 5.0, "font.family": "DejaVu Sans", "pdf.fonttype": 42,
                         "axes.edgecolor": INK2, "axes.linewidth": 0.4, "xtick.color": INK2, "ytick.color": INK2,
                         "xtick.major.width": 0.4, "ytick.major.width": 0.4, "axes.labelcolor": INK})
    fig, axs = plt.subplots(2, 2, figsize=(W_IN, 2.0), sharey=True)
    axs = axs.ravel()
    x = np.arange(len(LABELS)); bw = 0.42
    for ax, (pname, H) in zip(axs, panels):
        tx, ha = (0.98, "right") if pname in ("Clean", "Leet") else (0.03, "left")    # keep clear of the >512 bar
        ax.text(tx, 0.97, "mean / P95", transform=ax.transAxes, ha=ha, va="top", fontsize=4.3, color=INK2)
        for k, (m, mname, col) in enumerate(MODELS):
            h = H[m]
            ax.bar(x + (k - 0.5) * bw, byte_share(h), width=bw * 0.95, color=col, linewidth=0, label=mname)
            Ls = np.array(sorted(h)); C = np.array([h[l] for l in Ls]); cdf = np.cumsum(C) / C.sum()
            mu, p95 = (Ls * C).sum() / C.sum(), int(Ls[np.searchsorted(cdf, .95)])
            ax.text(tx, 0.97 - 0.1 * (k + 1), f"{mname} {mu:.2f} / {p95}", transform=ax.transAxes,
                    ha=ha, va="top", fontsize=4.3, color=col, fontweight="bold")
        ax.set_title(pname, fontsize=5.8, fontweight="bold", color=INK, pad=1.5)
        ax.set_ylim(0, 122); ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis="y", color=GRID, lw=0.3); ax.set_axisbelow(True)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        ax.tick_params(length=1.2, pad=0.8)
        ax.set_xticks(x); ax.set_xticklabels(LABELS if ax is not axs[0] else [], fontsize=4.3, rotation=90)
        ax.set_xlim(-0.6, len(LABELS) - 0.4)
    for ax in axs[::2]: ax.set_ylabel("% bytes", fontsize=5.0, labelpad=1)
    fig.supxlabel("patch length (bytes)", fontsize=5.0, y=0.0)
    axs[3].axis("off")                       # empty fourth slot holds the legend
    axs[3].legend(*axs[0].get_legend_handles_labels(), loc="center", frameon=False, fontsize=6.0,
                  handlelength=1.0, handletextpad=0.4)
    fig.tight_layout(pad=0.1, w_pad=0.3, h_pad=0.4, rect=(0, 0.015, 1, 1))
    fig.savefig(a.out); fig.savefig(R / "figs/paper_hist_blt_halfcol.png", dpi=500)
    print(a.out)


if __name__ == "__main__":
    main()
