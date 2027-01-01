#!/usr/bin/env python3
"""Draw the computation-boundary (patch) segmentation each parsing method
produces on example text from HellaSwag, ARC-Easy, and DCLM.

The parsers are deterministic and scale-independent, so the boundaries are
identical at 100M and 1B; we render one set per method and say so.

  Llama   : subword BPE (llama3 tiktoken)   -- token boundaries
  AU-Net  : word1 whitespace/word pooling   -- RegexPool.get_levels_mask
  BPEByte : bpe_br online greedy-root trie   -- RegexPool.get_levels_mask

Needs only the repo on sys.path (set below) and the llama3 tokenizer; no torch /
LD_LIBRARY_PATH (torch is imported only for the unused entropy path). Example
texts are hardcoded so this runs with no dataset access.

Run:  <repo>/lingua/.venv/bin/python reports/parse/parse_boundaries_draw.py
Writes parse_boundaries.{png,pdf} + parse_boundaries_dark.png beside this file.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# --- repo paths (this file lives at <repo>/reports/parse/) --------------------
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "lingua"))
TOK = os.environ.get("TOKENIZER_PATH",
                     os.path.join(ROOT, "tokenizer", "llama3", "tokenizer.model"))

from apps.aunet.data.regex_cutting import RegexPool, RegexArgs  # noqa: E402
from lingua.tokenizer import TikTokenTokenizer                  # noqa: E402

# paper model colors
COL = {"Llama": "#0072B2", "AU-Net": "#E69F00", "BPEByte": "#009E73"}

# --- example text: one representative item per source (ASCII, one line each) ---
EXAMPLES = {
    "HellaSwag": "A man is sitting on a roof. he starts pulling up roofing on a roof.",
    "ARC-Easy": "Question: Which technology was developed most recently?  Answer: cellular telephone",
    "DCLM": "Here what happened with me today. TimeMachine asked me whether I want to set a backup",
}


def build_parsers():
    def rpool(strategy, **kw):
        return RegexPool(RegexArgs(strategy=strategy, bpe_tokenizer_path=TOK, **kw))
    aunet = rpool({"word1": "1@1"})
    bpe = rpool({"bpe_br": "1@1"}, bpe_online=True,
                bpe_online_mode="greedy", bpe_online_placement="root")
    lt = TikTokenTokenizer(TOK)

    def llama_starts(text):
        toks = lt.tkt_model.decode_tokens_bytes(lt.tkt_model.encode_ordinary(text))
        starts, off = [], 0
        for t in toks:
            starts.append(off); off += len(t)
        return starts

    def mask_starts(pool, text):
        b = list(text.encode())
        m = pool.get_levels_mask(b)
        s = sorted({i for i, v in enumerate(m[:len(b)]) if v >= 1})
        return s if s and s[0] == 0 else [0] + s

    return {"Llama": llama_starts,
            "AU-Net": lambda t: mask_starts(aunet, t),
            "BPEByte": lambda t: mask_starts(bpe, t)}


def render(path, parsers, dark=False):
    surface = "#171a21" if dark else "white"
    ink = "#e6e6e6" if dark else "#111111"
    muted = "#9aa4b2" if dark else "#555555"
    order = ["Llama", "AU-Net", "BPEByte"]
    names = list(EXAMPLES)
    maxN = max(len(EXAMPLES[n].encode()) for n in names)  # ASCII -> bytes == chars

    fig, axes = plt.subplots(len(names), 1,
                             figsize=(min(0.135 * maxN + 1.6, 13), 2.05 * len(names)),
                             squeeze=False)
    fig.patch.set_facecolor(surface)
    for ax, name in zip(axes[:, 0], names):
        chars = list(EXAMPLES[name])
        N = len(chars)
        ax.set_facecolor(surface)
        rowH, gap = 1.0, 0.5
        for r, method in enumerate(order):
            starts = parsers[method](EXAMPLES[name])
            ends = starts[1:] + [N]
            y0 = (len(order) - 1 - r) * (rowH + gap)
            base = COL[method]
            for k, (s, e) in enumerate(zip(starts, ends)):
                ax.add_patch(Rectangle((s, y0), e - s, rowH, facecolor=base,
                                       alpha=0.34 if k % 2 else 0.16,
                                       edgecolor="none", zorder=1))
                ax.plot([s, s], [y0, y0 + rowH], color=base, lw=1.4, zorder=3)
            ax.plot([N, N], [y0, y0 + rowH], color=base, lw=1.4, zorder=3)
            for i, ch in enumerate(chars):
                ax.text(i + 0.5, y0 + rowH / 2, ch, ha="center", va="center",
                        family="monospace", fontsize=8.5, color=ink, zorder=4)
            ax.text(-0.6, y0 + rowH / 2, method, ha="right", va="center",
                    fontsize=9, color=base, fontweight="bold")
            ax.text(N + 0.6, y0 + rowH / 2, f"{len(starts)}", ha="left",
                    va="center", fontsize=8.5, color=muted)
        ax.set_xlim(-9, maxN + 4)
        ax.set_ylim(-0.3, len(order) * (rowH + gap))
        ax.axis("off")
        ax.set_title(f"{name}   ({N} chars)", loc="left", fontsize=10,
                     color=muted, pad=3, fontweight="bold")
    fig.suptitle("Computation-boundary segmentation per method "
                 "(identical at 100M and 1B — deterministic parsing)",
                 fontsize=11.5, fontweight="bold", color=ink, y=0.998)
    fig.text(0.5, 0.012,
             "Each shaded box is one computation patch; alternating shades mark "
             "consecutive patches, vertical bars are boundaries. Right-hand number "
             "= patch count (fewer = more pooling).",
             ha="center", fontsize=8.5, color=muted)
    fig.tight_layout(rect=(0, 0.03, 1, 0.965))
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor=surface)
    print("wrote", path)


if __name__ == "__main__":
    parsers = build_parsers()
    render(os.path.join(HERE, "parse_boundaries.png"), parsers)
    render(os.path.join(HERE, "parse_boundaries.pdf"), parsers)
    render(os.path.join(HERE, "parse_boundaries_dark.png"), parsers, dark=True)
