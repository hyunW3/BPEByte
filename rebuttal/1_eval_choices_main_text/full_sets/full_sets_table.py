#!/usr/bin/env python3
"""Robustness on the full HellaSwag (10,042) / ARC-Easy (2,376) sets vs. their first 2,000 items, for the three
matched 1B models: the bottom half of the "Robustness under other evaluation choices" table (tab:ctx_only).

Metric and aggregation are those of scripts/probes/paper_robustness_tables.py (cell()): acc_norm on HellaSwag / ARC,
acc on PIQA, PBP acc; Noise = mean of the 5 strategies (*_both), Typo = 4 edits x char/word (typoboth),
Despace = despaceall. A column is the mean over HellaSwag / ARC-Easy / ARC-Challenge / PIQA of |Delta|; the
"full sets" value replaces HellaSwag and ARC-Easy by their full-set runs (ARC-Challenge, 1,172 items, and PIQA,
1,838 items, are already complete in the paper runs). Avg = mean of PBP / Noise / Typo / Despace.
Full-run layout (run_full_hsarce.sh): <full>/<stage>/<model>_<task>/results.json.
Prefix check: where per-item results exist (Despace), the first 2,000 items of the full run must reproduce the
2,000-item run exactly.

  python full_sets_table.py --full <run_full_hsarce.sh OUT> [--md full_sets.md] [--json full_sets.json]
"""
import argparse, json, os, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("PROBES_DIR", os.path.join(HERE, "..", "..", "..", "scripts", "probes")))
import paper_robustness_tables as P  # noqa: E402

ARMS = (("llama", "Transformer"), ("aunet", "AUNet"), ("bpebyte", "BPEByte"))
FULL_TASKS = ("hellaswag", "arc_easy")
T4 = ("hellaswag", "arc_easy", "arc_challenge", "piqa")
AXES = (("pbp", "noise_pbp", "PBP"), ("noise", "noise_pbp", "Noise"), ("typo", "typo", "Typo"), ("despace", "despace", "Despace"))


def load_full(root):
    """model -> axis -> results merged over the two tasks (same key shapes as P.load_results)."""
    R = {}
    for arm, _ in ARMS:
        R[arm] = {}
        for ax, stage, _ in AXES:
            res = {}
            for t in FULL_TASKS:
                f = f"{root}/{stage}/{arm}_{t}/results.json"
                if os.path.exists(f):
                    res.update(json.load(open(f))["results"])
            R[arm][ax] = res
    return R


def prefix_ok(full, paper, t):
    """First 2,000 per-item Despace results of the full run == the 2,000-item run."""
    k = P._metric(t)
    for v in ("clean", "despaceall"):
        a, b = full.get(f"despace_mc_{t}_{v}"), paper.get(f"despace_mc_{t}_{v}")
        if not a or not b or "bits" not in a or "bits" not in b:
            return None
        if a["bits"][k][:2000] != b["bits"][k][:2000]:
            return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", required=True)
    ap.add_argument("--md")
    ap.add_argument("--json")
    a = ap.parse_args()
    F, Pp = load_full(a.full), P.load_results()

    def c(arm, t, ax, full):
        return P.cell(F[arm] if (full and t in FULL_TASKS) else Pp[arm], t, ax)

    def axis(arm, ax, full):
        return st.mean(abs(p - q) for q, p in [c(arm, t, ax, full) for t in T4])

    out = {"axes": {}, "per_task": {}, "prefix_check": {}}
    L = ["## Mean |Delta| over HellaSwag / ARC-Easy / ARC-Challenge / PIQA: full sets (2,000-item subsets)", "",
         "| Model | " + " | ".join(n for _, _, n in AXES) + " | Avg |", "|---|" + "---|" * (len(AXES) + 1)]
    for arm, an in ARMS:
        v = {ax: (axis(arm, ax, True), axis(arm, ax, False)) for ax, _, _ in AXES}
        avg = tuple(st.mean(v[ax][i] for ax, _, _ in AXES) for i in (0, 1))
        out["axes"][arm] = {**{ax: {"full": x, "subset2000": y} for ax, (x, y) in v.items()},
                            "avg": {"full": avg[0], "subset2000": avg[1]}}
        L.append(f"| {an} | " + " | ".join(f"{v[ax][0]:.2f} ({v[ax][1]:.2f})" for ax, _, _ in AXES) + f" | {avg[0]:.2f} ({avg[1]:.2f}) |")
    L += ["", "## Per task: clean / perturbed / Delta on the first 2,000 items -> the full set", "",
          "| Task | Perturbation | Model | clean | perturbed | Delta 2,000 | Delta full |", "|---|---|---|---|---|---|---|"]
    for t in FULL_TASKS:
        for ax, _, an in AXES:
            for arm, mn in ARMS:
                p, f = c(arm, t, ax, False), c(arm, t, ax, True)
                out["per_task"][f"{t}/{ax}/{arm}"] = {"subset2000": p, "full": f}
                L.append(f"| {P.TNAME[t]} | {an} | {mn} | {p[0]:.2f} -> {f[0]:.2f} | {p[1]:.2f} -> {f[1]:.2f} | {p[1]-p[0]:+.2f} | {f[1]-f[0]:+.2f} |")
    for arm, _ in ARMS:
        for t in FULL_TASKS:
            out["prefix_check"][f"{arm}/{t}"] = prefix_ok(F[arm]["despace"], Pp[arm]["despace"], t)
    L += ["", "Despace prefix check (first 2,000 items of the full run == the 2,000-item run): "
          + ", ".join(f"{k} {'ok' if v else ('n/a' if v is None else 'DIFF')}" for k, v in out["prefix_check"].items())]
    text = "\n".join(L)
    print(text)
    if a.md:
        open(a.md, "w").write(text + "\n")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
