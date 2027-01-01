"""Visualize BLT entropy patching: per-byte entropy, the rule's decision value, the theta threshold,
and the resulting patch boundaries -- so you can *see* where (and why) each patch opens.

Top panel : per-byte entropy H(x_t) (nats) with the patches shaded (alternating bands).
Bottom    : the rule's DECISION value -- monotonic dH_t = H_t - H_{t-1} (or global H_t) -- with the
            theta line; every position whose decision exceeds theta opens a patch (red marker).
X ticks   : the actual characters (printable; control bytes shown as their escape / hex).

Usage:
  python -m apps.aunet.viz_entropy_patching --ckpt <consolidated> [--text "..."] \
      [--rule monotonic] [--theta 0.6650 | --target-bps 4.5] [--newline-reset] --out viz.png
"""
import argparse
import numpy as np

from apps.aunet.data.entropy_patch import EntropyModel, calibrate_theta, _rule_values


DEFAULT_TEXT = "the cat sat on the mat. 0123456789 aaaa bbbb the the the quick brown fox!"


def char_label(b: int) -> str:
    if b == 0x0A:
        return "\\n"
    if b == 0x09:
        return "\\t"
    if b == 0x20:
        return "␣"
    if 33 <= b <= 126:
        return chr(b)
    return f"{b:02x}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="consolidated entropy-model dir")
    ap.add_argument("--text", default=DEFAULT_TEXT)
    ap.add_argument("--rule", default="monotonic", choices=["global", "monotonic"])
    ap.add_argument("--theta", type=float, default=None, help="fixed threshold; else calibrate to --target-bps")
    ap.add_argument("--target-bps", type=float, default=4.5)
    ap.add_argument("--newline-reset", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="/var/tmp/entropy_patching_viz.png")
    args = ap.parse_args()

    model = EntropyModel(args.ckpt, device=args.device)
    bs = list(args.text.encode())
    n = len(bs)
    H = np.asarray(model.entropies(bs, newline_reset=args.newline_reset), dtype=np.float64)  # (n,) nats

    # decision value per position t>=1 (len n-1): dH for monotonic, H for global
    dec = _rule_values(H, args.rule)                      # aligned to t in [1, n)
    theta = args.theta if args.theta is not None else calibrate_theta([H], args.rule, args.target_bps)

    # patch starts: position 0 forced, then every t with decision[t-1] > theta
    starts = [0] + [t for t in range(1, n) if dec[t - 1] > theta]
    bpp = n / len(starts)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.arange(n)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(max(10, n * 0.22), 6.2), sharex=True,
                                   gridspec_kw={"height_ratios": [1, 1], "hspace": 0.08})

    # shade alternating patches across BOTH panels (axvspan spans full height, doesn't rescale y)
    bounds = starts + [n]
    for i in range(len(starts)):
        if i % 2 == 0:
            a, b = bounds[i], bounds[i + 1]
            for ax in (ax1, ax2):
                ax.axvspan(a - 0.5, b - 0.5, color="0.92", zorder=0)

    # top: per-byte entropy
    ax1.plot(x, H, "-o", color="#1f77b4", ms=4, lw=1.2, zorder=3, label="H(x_t)  (nats)")
    for s in starts:
        ax1.axvline(s - 0.5, color="#d62728", lw=1.4, ls="-", alpha=0.8, zorder=2)
    ax1.set_ylabel("entropy H  (nats)")
    ax1.set_ylim(0, max(0.1, H.max() * 1.15))
    ax1.legend(loc="upper right", fontsize=8)
    ax1.set_title(f"Entropy patching — rule={args.rule}, theta={theta:.4f} nats, "
                  f"{len(starts)} patches over {n} bytes = {bpp:.2f} bytes/patch"
                  + ("  [newline_reset]" if args.newline_reset else ""))

    # bottom: decision value vs threshold
    xd = np.arange(1, n)                                  # decision aligned to t>=1
    ax2.plot(xd, dec, "-o", color="#2ca02c", ms=4, lw=1.2, zorder=3,
             label=("dH = H_t - H_{t-1}" if args.rule == "monotonic" else "H_t"))
    ax2.axhline(theta, color="#d62728", lw=1.6, ls="--", zorder=2, label=f"theta = {theta:.3f}")
    hit = xd[dec > theta]
    ax2.plot(hit, dec[dec > theta], "v", color="#d62728", ms=9, zorder=4, label="boundary (decision > theta)")
    ax2.set_ylabel("decision value  (nats)")
    ax2.set_xlabel("byte position  (character below)")
    lo, hi = float(dec.min()), float(dec.max())
    pad = max(0.2, 0.12 * (hi - lo))
    ax2.set_ylim(min(lo, theta) - pad, max(hi, theta) + pad)
    ax2.legend(loc="upper right", fontsize=8)

    # character x-tick labels
    ax2.set_xticks(x)
    ax2.set_xticklabels([char_label(b) for b in bs], fontsize=8, family="monospace")
    ax2.set_xlim(-0.7, n - 0.3)
    for s in starts:
        ax2.axvline(s - 0.5, color="#d62728", lw=1.4, alpha=0.8, zorder=2)

    fig.savefig(args.out, dpi=140, bbox_inches="tight")
    print(f"wrote {args.out}")
    print(f"rule={args.rule} theta={theta:.4f} patches={len(starts)} bytes={n} bytes/patch={bpp:.3f}")
    # also print the patches as text for a quick sanity read
    segs = [bytes(bs[bounds[i]:bounds[i + 1]]).decode("utf-8", "replace") for i in range(len(starts))]
    print("patches: " + " | ".join(repr(s) for s in segs))


if __name__ == "__main__":
    main()
