"""Gather + visualize the 100M BPEByte boundary ablation results.
Reads each variant's runs/ablation_100M/<v>/{metrics.jsonl, evals/*/results.json,
metrics.validation.jsonl}, prints a markdown table, and writes loss + downstream-eval PNGs.
Run: python -m apps.aunet.ablation_results
"""
import json, os, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = "/path/to/workspace/AUNet/runs/ablation_100M"
OUT = "/path/to/workspace/AUNet/runs/ablation_100M"
VARIANTS = [
    ("v1_committed", "V1 full-fix (committed)"),
    ("v2_online", "V2 online (baseline)"),
    ("v3_offline", "V3 offline"),
    ("v4_root_greedy", "V4 root+greedy"),
    ("v5_distilled", "V5 distilled (S1)"),
    ("v6_prefix_free", "V6 prefix-free (S3)"),
]
COLORS = {"v1_committed": "#1f77b4", "v2_online": "#ff7f0e",
          "v3_offline": "#2ca02c", "v4_root_greedy": "#d62728",
          "v5_distilled": "#9467bd", "v6_prefix_free": "#8c564b"}


def read_loss(vdir):
    """Per-step training loss from metrics.jsonl -> (steps, loss)."""
    p = os.path.join(vdir, "metrics.jsonl")
    steps, loss = [], []
    if not os.path.exists(p):
        return np.array([]), np.array([])
    for line in open(p):
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except Exception:
            continue
        if d.get("acc_step", 0) != 0:  # log only at acc_step 0 (one per optimizer step group)
            pass
        l = d.get("loss/out", d.get("ce/out"))
        s = d.get("global_step")
        if l is not None and s is not None:
            steps.append(s); loss.append(l)
    return np.array(steps), np.array(loss)


def _metric(m):
    """Pick the headline metric from a task's result dict: acc_norm for mc, exact_match for gen."""
    for k in ("acc_norm,none", "exact_match,none", "acc,none"):
        if k in m:
            return float(m[k])
    for k, v in m.items():
        if k.endswith(",none") and not k.startswith(("acc_norm_stderr", "acc_stderr")) \
           and "stderr" not in k and isinstance(v, (int, float)):
            return float(v)
    return None


def read_evals(vdir):
    """Latest evals/<step>/results.json -> {task: metric}."""
    edirs = sorted(glob.glob(os.path.join(vdir, "evals*", "*")))  # evals/ and evals_deferred/
    out = {}
    for ed in edirs:  # take the last (highest step) that has each task
        rp = os.path.join(ed, "results.json")
        if not os.path.exists(rp):
            continue
        try:
            d = json.load(open(rp))
        except Exception:
            continue
        res = d.get("results", d)
        for task, m in res.items():
            if isinstance(m, dict):
                v = _metric(m)
                if v is not None:
                    out[task] = v
    return out


def read_bpb(vdir):
    """Held-out bits-per-byte from the last validation metrics line."""
    p = os.path.join(vdir, "metrics.validation.jsonl")
    if not os.path.exists(p):
        return None
    last = None
    for line in open(p):
        line = line.strip()
        if line:
            try:
                last = json.loads(line)
            except Exception:
                pass
    if not last:
        return None
    for k in ("nll_per_byte", "bpb", "loss/out", "nll/out"):
        if k in last:
            return float(last[k])
    return None


def main():
    data = {}
    for v, label in VARIANTS:
        vdir = os.path.join(ROOT, v)
        data[v] = {
            "label": label,
            "steps": None, "loss": None,
            "evals": read_evals(vdir),
            "bpb": read_bpb(vdir),
        }
        s, l = read_loss(vdir)
        data[v]["steps"], data[v]["loss"] = s, l

    TASKS = ["hellaswag", "hellaswag_gen", "arc_easy", "arc_easy_gen"]

    # ---- markdown table ----
    print("\n## Ablation results (100M / ~2.3B tokens, ratio-5)\n")
    hdr = "| variant | HS mc(acc_norm) | HS gen(EM) | HS gap | ARC-E mc | ARC-E gen(EM) | ARC-E gap | BPB |"
    print(hdr); print("|" + "---|" * 8)
    for v, label in VARIANTS:
        e = data[v]["evals"]
        hs, hsg = e.get("hellaswag"), e.get("hellaswag_gen")
        ae, aeg = e.get("arc_easy"), e.get("arc_easy_gen")
        hsgap = (hsg - hs) if (hs is not None and hsg is not None) else None
        aegap = (aeg - ae) if (ae is not None and aeg is not None) else None
        bpb = data[v]["bpb"]
        f = lambda x: f"{x:.4f}" if isinstance(x, float) else "—"
        print(f"| {label} | {f(hs)} | {f(hsg)} | {f(hsgap)} | {f(ae)} | {f(aeg)} | {f(aegap)} | {f(bpb)} |")

    # ---- loss curves ----
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for v, label in VARIANTS:
        s, l = data[v]["steps"], data[v]["loss"]
        if s is not None and len(s) > 1:
            # light smoothing for readability
            if len(l) > 50:
                k = max(1, len(l) // 300)
                sm = np.convolve(l, np.ones(k) / k, mode="valid")
                ax.plot(s[:len(sm)], sm, label=label, color=COLORS[v], lw=1.4)
            else:
                ax.plot(s, l, label=label, color=COLORS[v], lw=1.4)
    ax.set_xlabel("step"); ax.set_ylabel("training CE loss (bytes)")
    ax.set_title("100M BPEByte ablation — training loss")
    ax.legend(); ax.grid(alpha=0.3)
    f1 = os.path.join(OUT, "ablation_loss.png")
    fig.tight_layout(); fig.savefig(f1, dpi=130); plt.close(fig)
    print(f"\nsaved {f1}")

    # ---- downstream eval grouped bars (mc vs gen per task per variant) ----
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, (mc, gen, name) in zip(
        axes, [("hellaswag", "hellaswag_gen", "HellaSwag"), ("arc_easy", "arc_easy_gen", "ARC-Easy")]
    ):
        labels = [lab for _, lab in VARIANTS]
        mc_vals = [data[v]["evals"].get(mc, np.nan) for v, _ in VARIANTS]
        gen_vals = [data[v]["evals"].get(gen, np.nan) for v, _ in VARIANTS]
        x = np.arange(len(VARIANTS)); w = 0.38
        ax.bar(x - w / 2, mc_vals, w, label="mc (acc_norm)", color="#4c72b0")
        ax.bar(x + w / 2, gen_vals, w, label="gen (exact_match)", color="#dd8452")
        ax.axhline(0.25 if "Hella" in name else 0.25, ls="--", c="gray", alpha=0.6, lw=1,
                   label="chance")
        ax.set_xticks(x); ax.set_xticklabels([l.split(" ")[0] for l in labels], rotation=0)
        ax.set_title(name); ax.set_ylabel("accuracy"); ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("100M BPEByte ablation — downstream eval (mc vs generation)")
    f2 = os.path.join(OUT, "ablation_downstream.png")
    fig.tight_layout(); fig.savefig(f2, dpi=130); plt.close(fig)
    print(f"saved {f2}")

    # ---- mc_gen - mc gap (the headline) ----
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(VARIANTS)); w = 0.38
    hs_gap = [(data[v]["evals"].get("hellaswag_gen", np.nan) - data[v]["evals"].get("hellaswag", np.nan))
              for v, _ in VARIANTS]
    ae_gap = [(data[v]["evals"].get("arc_easy_gen", np.nan) - data[v]["evals"].get("arc_easy", np.nan))
              for v, _ in VARIANTS]
    ax.bar(x - w / 2, hs_gap, w, label="HellaSwag", color="#1f77b4")
    ax.bar(x + w / 2, ae_gap, w, label="ARC-Easy", color="#2ca02c")
    ax.axhline(0, c="k", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([l.split(" ")[0] for l, in [(l,) for _, l in VARIANTS]])
    ax.set_ylabel("gen − mc  (negative = generation degrades)")
    ax.set_title("Headline: mc_gen − mc gap per variant (closer to 0 = decode matches training)")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    f3 = os.path.join(OUT, "ablation_gap.png")
    fig.tight_layout(); fig.savefig(f3, dpi=130); plt.close(fig)
    print(f"saved {f3}")

    # persist the parsed numbers
    dump = {v: {"evals": data[v]["evals"], "bpb": data[v]["bpb"]} for v, _ in VARIANTS}
    json.dump(dump, open(os.path.join(OUT, "ablation_summary.json"), "w"), indent=2)
    print("saved ablation_summary.json")


if __name__ == "__main__":
    main()
