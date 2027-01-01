#!/usr/bin/env python3
"""Star (radar) plot of the 1.3B trio + BLT over 7 axes, all oriented higher = better.

Axes (raw values from tab:main_13b): 0-shot downstream avg, forward latency,
PBP / Noise / Typo / Despace |Delta-acc|; retrieval = S-NIAH-3 (UUID), S-NIAH (six-task mean, = main table),
S-NIAH-rep (repeated-haystack mean). Near-ceiling S-NIAH-1/2 are not separate axes: min-max would blow up
<1-point differences.
Each axis is min-max normalized across the plotted models (rim = best model,
inner ring = worst); lower-is-better metrics are inverted before normalizing.
Axis labels carry the raw worst -> best range so directions stay readable.
Axes are grouped into three families (Quality / Retrieval / Robustness),
marked by colored arcs outside the rim.

Run:  python reports/parse/star_draw.py   (writes star.png/.pdf beside this file)
"""
import os
from math import pi

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath

COL = { "BPEByte (ours)": "#009E73","Transformer": "#0072B2", "AUNet": "#E69F00", "BLT": "#CC79A7",
       "H-Net": "#56B4E9"}
STYLE = {"Transformer": "-", "AUNet": "-", "BPEByte (ours)": "-", "BLT": "--",
         "H-Net": "--"}   # dashed = external (H-Net = 1-stage XL)

# (label, higher_is_better, {model: raw}) — raw numbers of tab:main_13b,
# ordered clockwise from the top so the three families are contiguous.
AXES = [
    # -- Quality (right sector) --
    # downstream: per-item reruns of all five models (reports/ci_main_table/ci.json); BLT = official
    # bytelatent with its sliding windows, batch 1.
    ("0-shot", True,
     {"Transformer": 59.9, "AUNet": 60.1, "BPEByte (ours)": 60.3, "BLT": 63.3,
      "H-Net": 59.1}),
    ("3-shot", True,
     {"Transformer": 61.9, "AUNet": 62.4, "BPEByte (ours)": 62.5, "BLT": 66.2,
      "H-Net": 62.1}),
    ("5-shot", True,
     {"Transformer": 61.8, "AUNet": 63.0, "BPEByte (ours)": 62.7, "BLT": 66.6,
      "H-Net": 62.5}),
    ("       Prefill\n       latency", False,   # tab:main_13b prefill ms/KiB, fastest setting per model, RTX A5000 (2026-10-04)
     {"Transformer": 11.9, "AUNet": 10.2, "BPEByte (ours)": 11.0, "BLT": 43.8,   # BLT theta=1.34, released code + windows
      "H-Net": 15.5}),
    ("     Decode\n     latency", False,   # tab:main_13b decode ms/byte, batch 1, 4096-B context; AUNet with its released boundary rule
     {"Transformer": 1.91, "AUNet": 3.87, "BPEByte (ours)": 2.22, "BLT": 144.3,
      "H-Net": 9.78}),
    # -- Retrieval (bottom sector) --
    ("  S-NIAH-3", True,   # tab:sniah_full means over 0.5k/1k/2k + fit-4k cells, n=250/cell, per-item reruns (reports/niah/final)
     {"Transformer": 0.936, "AUNet": 0.555, "BPEByte (ours)": 0.956, "BLT": 0.985,
      "H-Net": 0.859}),
    ("S-NIAH", True,     # mean of the six S-NIAH tasks (orig + repeated haystack) = tab:main_13b column (sniah_summary.json overall6)
     {"Transformer": 0.985, "AUNet": 0.847, "BPEByte (ours)": 0.986, "BLT": 0.953, "H-Net": 0.947}),
    ("S-NIAH-rep", True,  # mean of S-NIAH-1/2/3-rep (64-byte window repeated; tab:sniah_rep), shows BLT's repetition weakness
     {"Transformer": 0.991, "AUNet": 0.846, "BPEByte (ours)": 0.986, "BLT": 0.928, "H-Net": 0.955}),
    # -- Robustness (upper-left sector) --
    # unified 5-task protocol (HS/ARC-E/ARC-C/PIQA/BoolQ, limit 2000):
    # scripts/probes/paper_robustness_tables.py (axis means printed there).
    ("Despace", False,
     # acc_norm on HellaSwag/ARC, acc on PIQA/BoolQ (paper db59d25; reports/format_robustness/robust_piqa_acc.json)
     {"Transformer": 14.11, "AUNet": 21.90, "BPEByte (ours)": 13.76, "BLT": 7.28,
      "H-Net": 12.53}),
    ("PBP", False,   # BLT: all 5 tasks with its local windows restored (reports/robustness_ext/blt_pbp_*.json)
     {"Transformer": 10.65, "AUNet": 0.05, "BPEByte (ours)": 0.14, "BLT": 0.0,
      "H-Net": 0.00}),
    ("Noise", False,
     {"Transformer": 14.22, "AUNet": 11.04, "BPEByte (ours)": 11.43, "BLT": 12.70,
      "H-Net": 11.84}),
    ("Typo", False,
     {"Transformer": 5.80, "AUNet": 3.94, "BPEByte (ours)": 3.78, "BLT": 4.05,
      "H-Net": 4.84}),
]
LO = 0.15   # worst model sits on this ring, not at the center pole

# Downstream-accuracy axes: absolute differences are small, so min-max
# stretching the ~1-pp spread over the full radius overstates them. These axes
# instead use a fixed absolute scale: LO ring = 55.0, rim = 63.0 (values
# outside are clamped), so equal radial distances mean equal accuracy gaps.
PERF_RANGE = {"0-shot": (55.0, 67.0), "3-shot": (55.0, 67.0),
              "5-shot": (55.0, 67.0)}

# (name, first axis idx, last axis idx, arc color, label color)
GROUPS = [
    ("Performance",    0, 4,  "#F2DE7C", "#9C7A00"),
    ("Retrieval",  5, 7,  "#8FD694", "#1F7A33"),
    ("Robustness", 8, 11, "#F5B26B", "#B35A00"),
]
ARC_R, LAB_R = 1.45, 1.56   # radius of the arc band / of the family label


def norm(raw, hib, vrange=None):
    raw = {m: v for m, v in raw.items() if v is not None}      # missing value -> no vertex
    vals = list(raw.values())
    best, worst = (max(vals), min(vals)) if hib else (min(vals), max(vals))
    if vrange is not None:
        lo, hi = vrange
        frac = {m: min(1.0, max(0.0, (raw[m] - lo) / (hi - lo))) for m in raw}
        return {m: LO + (1 - LO) * frac[m] for m in raw}
    if best == worst:
        return {m: 1.0 for m in raw}
    return {m: LO + (1 - LO) * (raw[m] - worst) / (best - worst) for m in raw}


def curved_text(ax, theta_c, r, text, color, fontsize=14):
    """Draw `text` centered on data angle theta_c, each glyph following the
    circle of radius r (letters flip upright when the label sits below the
    horizontal midline). Call only after the figure layout is final."""
    fig = ax.figure
    fig.canvas.draw()   # finalize transforms before measuring
    tr = ax.transData.transform
    x0, y0 = tr((0.0, 0.0))
    px_per_unit = np.hypot(*(tr((0.0, 1.0)) - (x0, y0)))
    fp = FontProperties(size=fontsize, weight="bold")
    px = fig.dpi / 72.0
    widths = []
    for ch in text:
        ext = TextPath((0, 0), ch, prop=fp).get_extents()
        widths.append((ext.width if ext.width > 0 else 0.5 * fontsize) * px)
    kern = 0.10 * fontsize * px
    span = (sum(widths) + kern * (len(text) - 1)) / (r * px_per_unit)
    xc, yc = tr((theta_c, r))
    flip = yc < y0          # lower half: mirror so the label reads upright
    if flip:
        text, widths = text[::-1], widths[::-1]
    t = theta_c - span / 2
    for ch, w in zip(text, widths):
        aw = w / (r * px_per_unit)
        tc = t + aw / 2
        x, y = tr((tc, r))
        rot = np.degrees(np.arctan2(y - y0, x - x0)) - 90 + (180 if flip else 0)
        ax.text(tc, r, ch, rotation=rot, rotation_mode="anchor",
                ha="center", va="center", fontsize=fontsize,
                fontweight="bold", color=color, clip_on=False)
        t += aw + kern / (r * px_per_unit)


def draw(path, paper=False):
    scores = {m: [] for m in COL}
    for label, hib, raw in AXES:
        if "latency" in label:
            # latencies span two orders of magnitude (BLT decode 144 vs 1.9 ms/byte): min-max on a log
            # scale, so equal radial gaps mean equal speed RATIOS instead of BLT squashing the rest.
            raw = {m: (np.log(v) if v is not None else None) for m, v in raw.items()}
        n = norm(raw, hib, vrange=PERF_RANGE.get(label.strip()))
        for m in COL:
            scores[m].append(n.get(m))
    K = len(AXES)
    ang = [2 * pi * i / K for i in range(K)]
    ang_c = ang + ang[:1]
    step = 2 * pi / K

    fig, ax = plt.subplots(figsize=(6.4, 6.0), subplot_kw=dict(polar=True))
    ax.set_theta_offset(pi / 2)
    ax.set_theta_direction(-1)
    for m in COL:
        pts = [(a, v) for a, v in zip(ang, scores[m]) if v is not None]   # skip axes without a value
        a_m = [a for a, _ in pts] + [pts[0][0]]
        v = [v for _, v in pts] + [pts[0][1]]
        ax.plot(a_m, v, STYLE[m], color=COL[m], lw=2, zorder=3, label=m)
        ax.fill(a_m, v, color=COL[m], alpha=0.06, zorder=2)
    ax.set_xticks(ang)
    ax.set_xticklabels([a[0] for a in AXES], fontsize=12)
    ax.set_yticks([LO, 0.5, 1.0])
    ax.set_yticklabels([])
    ax.set_ylim(0, 1.06)
    ax.grid(color="#e1e0d9", lw=0.7)
    ax.spines["polar"].set_visible(False)
    ax.tick_params(pad=2)

    # family arcs outside the rim (sketch: Quality right, Retrieval bottom,
    # Robustness upper left)
    for name, i0, i1, c_arc, c_lab in GROUPS:
        t0, t1 = ang[i0] - 0.38 * step, ang[i1] + 0.38 * step
        ts = np.linspace(t0, t1, 80)
        ax.plot(ts, np.full_like(ts, ARC_R), color=c_arc, lw=7.5, alpha=0.9,
                solid_capstyle="round", clip_on=False, zorder=1)

    if paper:
        leg = ax.legend(loc="upper left", bbox_to_anchor=(-0.24, 1.16), fontsize=12,
                        frameon=False, handlelength=1.6)
    else:
        leg = ax.legend(loc="upper left", bbox_to_anchor=(-0.62, 1.24), fontsize=12,
                        frameon=False)
        # ax.set_title("1B-scale performance & robustness — higher is better\n"
        #              "(rim = best model per axis; dashed = external reference)", fontsize=9.5, pad=42)
    fig.tight_layout()
    # curved family labels, drawn after tight_layout so transforms are final
    for name, i0, i1, _, c_lab in GROUPS:
        t0, t1 = ang[i0] - 0.38 * step, ang[i1] + 0.38 * step
        curved_text(ax, 0.5 * (t0 + t1), LAB_R, name, c_lab)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    print("wrote", path)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    draw(os.path.join(here, "radar.png"))
    draw(os.path.join(here, "radar.pdf"))
    # draw(os.path.join(here, "radar_paper.pdf"), paper=True)
