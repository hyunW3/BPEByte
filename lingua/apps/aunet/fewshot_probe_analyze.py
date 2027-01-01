"""Analyse fewshot_probe outputs -> markdown report + json (tests 1, 3, 4).

    python apps/aunet/fewshot_probe_analyze.py --root reports/fewshot_probe [--out REPORT.md]

Per-task headline metric follows the paper tables: acc_norm (per-char, lm-eval) for
ARC-E/ARC-C/HellaSwag/PIQA, acc for BoolQ/WinoGrande. 5-bench = HS, ARC-E, BoolQ, PIQA, Wino.
Docs left-truncated in any run (Llama ctx 2047) are excluded from every model. All CIs are paired bootstraps over docs (docs resampled independently within each task, the
5-bench mean is the macro mean of the resampled task means), 10k resamples, 95% percentile.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

TASKS = ["arc_easy", "arc_challenge", "boolq", "hellaswag", "piqa", "winogrande"]
BENCH5 = ["hellaswag", "arc_easy", "boolq", "piqa", "winogrande"]
METRIC = {"arc_easy": "acc_norm", "arc_challenge": "acc_norm", "hellaswag": "acc_norm",
          "piqa": "acc_norm", "boolq": "acc", "winogrande": "acc"}
MODELS = ["llama", "root_greedy", "aunet2"]
DIR = {m: m for m in MODELS}  # --byte_suffix _vnfix points the byte models at their rerun dirs
NAME = {"llama": "Llama 1.8B", "root_greedy": "root_greedy", "aunet2": "AU-Net2"}
SHORT = {"arc_easy": "ARC-E", "arc_challenge": "ARC-C", "boolq": "BoolQ", "hellaswag": "HS",
         "piqa": "PIQA", "winogrande": "Wino"}
B = 10000
RNG = np.random.default_rng(0)


def load(root: Path, m, task, cond):
    p = root / DIR[m] / task / f"{cond}.jsonl"
    if not p.exists():
        return None
    return [json.loads(l) for l in open(p)]


_EXCL = {}


def excluded(root: Path, task):
    """Docs left-truncated in ANY cond of ANY model are dropped everywhere (keeps pairs aligned)."""
    if task not in _EXCL:
        ex = set()
        for p in root.glob(f"*/{task}/k*.jsonl"):
            for l in open(p):
                if '"trunc": true' in l:
                    ex.add(json.loads(l)["i"])
        _EXCL[task] = ex
    return _EXCL[task]


def correct(rows, metric, excl=frozenset()):
    rows = [r for r in rows if r["i"] not in excl]
    out = np.empty(len(rows))
    for n, r in enumerate(rows):
        ll = np.asarray(r["ll"], float)
        if metric == "acc_norm":
            ll = ll / np.asarray(r["clen"], float)
        out[n] = float(int(np.argmax(ll)) == r["gold"])
    return out


def vec(root, m, task, cond, metric=None):
    rows = load(root, m, task, cond)
    return None if rows is None else correct(rows, metric or METRIC[task], excluded(root, task))


def boot_idx(n):
    return RNG.integers(0, n, size=(B, n))


_IDX = {}


def idx_for(task, n):
    if (task, n) not in _IDX:
        _IDX[(task, n)] = boot_idx(n)
    return _IDX[(task, n)]


def ci(samples):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return lo, hi


def fmt_ci(point, lo, hi, scale=100):
    star = "" if lo <= 0 <= hi else " *"
    return f"{point * scale:+.2f} [{lo * scale:+.2f}, {hi * scale:+.2f}]{star}"


def paired_stat(per_task, tasks):
    """per_task[t] = per-doc vector (already a difference or a value). Returns point, bootstrap
    samples of the macro mean over `tasks`."""
    pts, bs = [], []
    for t in tasks:
        v = per_task[t]
        pts.append(v.mean())
        bs.append(v[idx_for(t, len(v))].mean(axis=1))
    return float(np.mean(pts)), np.mean(bs, axis=0)


def mcnemar(a, b):
    n01 = int(((a == 1) & (b == 0)).sum())
    n10 = int(((a == 0) & (b == 1)).sum())
    n = n01 + n10
    if n == 0:
        return 1.0
    # exact two-sided binomial
    k = min(n01, n10)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n * 2
    return min(1.0, p)


# ------------------------------------------------------------------------ test 1 --
def test1(root, L):
    L.append("## Test 1 — is the few-shot advantage real? (paired, multi-seed)\n")
    L.append("Accuracy (%) by shots; 5-shot = mean ± sd over fewshot seeds {1234, 1, 2}. "
             "HellaSwag = first 3000 val docs.\n")
    res = {}
    for m in MODELS:
        res[m] = {}
        for t in TASKS:
            r = {}
            for k in (0, 1, 3):
                v = vec(root, m, t, f"k{k}_s1234_gold")
                if v is not None:
                    r[k] = v
            r5 = [vec(root, m, t, f"k5_s{s}_gold") for s in (1234, 1, 2)]
            r["5s"] = [x for x in r5 if x is not None]
            res[m][t] = r
    # table: per model per task
    hdr = "| model | shots | " + " | ".join(SHORT[t] for t in TASKS) + " | 5-bench |"
    L += [hdr, "|" + "---|" * (len(TASKS) + 3)]
    for m in MODELS:
        for k in (0, 1, 3, "5"):
            cells, b5 = [], []
            for t in TASKS:
                r = res[m][t]
                if k == "5":
                    if not r["5s"]:
                        cells.append("—"); continue
                    accs = [x.mean() * 100 for x in r["5s"]]
                    cells.append(f"{np.mean(accs):.1f}±{np.std(accs):.1f}" if len(accs) > 1 else f"{accs[0]:.1f}")
                    if t in BENCH5:
                        b5.append(np.mean(accs))
                else:
                    if k not in r:
                        cells.append("—"); continue
                    cells.append(f"{r[k].mean() * 100:.1f}")
                    if t in BENCH5:
                        b5.append(r[k].mean() * 100)
            b5s = f"{np.mean(b5):.2f}" if len(b5) == 5 else "—"
            L.append(f"| {NAME[m]} | {k} | " + " | ".join(cells) + f" | {b5s} |")
    L.append("")

    def avg5(m, t):  # per-doc mean correctness over the 3 seeds
        xs = res[m][t]["5s"]
        return np.mean(xs, axis=0) if xs else None

    ok = lambda m: all(res[m][t]["5s"] and 0 in res[m][t] for t in BENCH5)
    out = {}
    L.append("### Paired differences (pp, 95% bootstrap CI over docs; * = CI excludes 0)\n")
    L.append("`gain` = 5-shot (seed-avg) − 0-shot within a model. `DiD` = gain(model) − gain(Llama), "
             "the quantity behind \"few-shot helps the byte model more\".\n")
    L.append("| comparison | " + " | ".join(SHORT[t] for t in BENCH5) + " | 5-bench |")
    L.append("|" + "---|" * (len(BENCH5) + 2))
    rows = []
    for m in MODELS:
        if ok(m):
            rows.append((f"gain {NAME[m]}", {t: avg5(m, t) - res[m][t][0] for t in BENCH5}))
    for m in ("root_greedy", "aunet2"):
        if ok(m) and ok("llama"):
            rows.append((f"5-shot {NAME[m]} − Llama", {t: avg5(m, t) - avg5("llama", t) for t in BENCH5}))
            rows.append((f"0-shot {NAME[m]} − Llama", {t: res[m][t][0] - res["llama"][t][0] for t in BENCH5}))
            rows.append((f"DiD {NAME[m]} − Llama", {t: (avg5(m, t) - res[m][t][0]) - (avg5("llama", t) - res["llama"][t][0]) for t in BENCH5}))
    for name, d in rows:
        cells = []
        for t in BENCH5:
            v = d[t]
            lo, hi = ci(v[idx_for(t, len(v))].mean(axis=1))
            cells.append(fmt_ci(v.mean(), lo, hi))
        p, bs = paired_stat(d, BENCH5)
        lo, hi = ci(bs)
        cells.append(fmt_ci(p, lo, hi))
        out[name] = {"5bench": [p, lo, hi]}
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    L.append("")

    # per-seed 5-bench, to show seed sensitivity
    L.append("### Seed sensitivity (5-bench, 5-shot)\n")
    L.append("| model | seed 1234 | seed 1 | seed 2 | sd | Δ vs Llama per seed |")
    L.append("|---|---|---|---|---|---|")
    per_seed = {}
    for m in MODELS:
        if not ok(m):
            continue
        per_seed[m] = [np.mean([res[m][t]["5s"][i].mean() * 100 for t in BENCH5]) for i in range(len(res[m][BENCH5[0]]["5s"]))]
    for m, v in per_seed.items():
        dv = ", ".join(f"{a - b:+.2f}" for a, b in zip(v, per_seed.get("llama", v))) if m != "llama" else "—"
        L.append(f"| {NAME[m]} | " + " | ".join(f"{x:.2f}" for x in v) + f" | {np.std(v):.2f} | {dv} |")
    L.append("")

    # McNemar per seed at 5-shot, root_greedy vs llama
    if ok("root_greedy") and ok("llama"):
        L.append("### McNemar (root_greedy vs Llama, 5-shot, per seed; exact two-sided p)\n")
        L.append("| seed | " + " | ".join(SHORT[t] for t in BENCH5) + " |")
        L.append("|" + "---|" * (len(BENCH5) + 1))
        for i, s in enumerate((1234, 1, 2)):
            L.append(f"| {s} | " + " | ".join(f"{mcnemar(res['root_greedy'][t]['5s'][i], res['llama'][t]['5s'][i]):.3f}" for t in BENCH5) + " |")
        L.append("")

    # acc vs acc_norm decomposition: does the winner flip with the metric?
    L.append("### Metric sensitivity (5-shot seed-avg, acc vs acc_norm, root_greedy − Llama, pp)\n")
    L.append("| task | Δacc | Δacc_norm |")
    L.append("|---|---|---|")
    for t in ("arc_easy", "arc_challenge", "hellaswag", "piqa"):
        if not (ok("root_greedy") and ok("llama")):
            break
        dd = {}
        for met in ("acc", "acc_norm"):
            a = np.mean([vec(root, "root_greedy", t, f"k5_s{s}_gold", met) for s in (1234, 1, 2)], axis=0)
            b = np.mean([vec(root, "llama", t, f"k5_s{s}_gold", met) for s in (1234, 1, 2)], axis=0)
            v = a - b
            lo, hi = ci(v[idx_for(t, len(v))].mean(axis=1))
            dd[met] = fmt_ci(v.mean(), lo, hi)
        L.append(f"| {SHORT[t]} | {dd['acc']} | {dd['acc_norm']} |")
    L.append("")
    return res, out


# ----------------------------------------------------------------- label bias (1/3) --
def boolq_bias(root, L):
    L.append("## Test 3a — BoolQ label bias and content-free calibration\n")
    L.append("`P(yes)` = mean over docs of softmax(ll_yes, ll_no). Gold yes-rate on BoolQ val = "
             "{gold:.1f}%. `cf` = eval doc replaced by \"N/A\" (demos unchanged, per doc), "
             "`calibrated acc` = argmax after subtracting the per-doc content-free log-odds "
             "(Zhao et al. 2021).\n")
    rows = []
    gold_rate = None
    for m in MODELS:
        for cond in ["k0_s1234", "k5_s1234", "k5_s1", "k5_s2"]:
            ex = excluded(root, "boolq")
            g = load(root, m, "boolq", f"{cond}_gold")
            cf = load(root, m, "boolq", f"{cond}_contentfree")
            g = g and [r for r in g if r["i"] not in ex]
            cf = cf and [r for r in cf if r["i"] not in ex]
            if g is None:
                continue
            lo = np.array([r["ll"][1] - r["ll"][0] for r in g])  # choices = [no, yes]
            gold = np.array([r["gold"] for r in g])
            gold_rate = gold.mean() * 100
            acc = ((lo > 0).astype(int) == gold).mean() * 100
            pyes = (lo > 0).mean() * 100
            pyes_soft = (1 / (1 + np.exp(-lo))).mean() * 100
            if cf is not None:
                lcf = np.array([r["ll"][1] - r["ll"][0] for r in cf])
                cal = (((lo - lcf) > 0).astype(int) == gold).mean() * 100
                cf_p = (1 / (1 + np.exp(-lcf))).mean() * 100
                rows.append((NAME[m], cond, acc, pyes, pyes_soft, cf_p, cal))
            else:
                rows.append((NAME[m], cond, acc, pyes, pyes_soft, None, None))
    L[-1] = L[-1].format(gold=gold_rate or float("nan"))
    L.append("| model | cond | acc | %pred yes | mean P(yes) | cf P(yes) | calibrated acc | Δ(cal−raw) |")
    L.append("|---|---|---|---|---|---|---|---|")
    for n, c, a, py, ps, cf, cal in rows:
        cfs = f"{cf:.1f}" if cf is not None else "—"
        cals = f"{cal:.1f}" if cal is not None else "—"
        d = f"{cal - a:+.1f}" if cal is not None else "—"
        L.append(f"| {n} | {c} | {a:.1f} | {py:.1f} | {ps:.1f} | {cfs} | {cals} | {d} |")
    L.append("")


# ------------------------------------------------------------------- posloss (3b) --
def posloss(root, L):
    L.append("## Test 3b — where does the context help? per-segment loss across demonstrations\n")
    L.append("bits/byte of each segment of demo d (d = 0..4; `eval` = the test item), 5-shot seed 1234 "
             "prompts, first 500 docs. Token NLL of Llama is assigned to the segment holding the "
             "token's last byte. `rel` = bpb(demo 4) / bpb(demo 0): < 1 means the model got better at "
             "that segment type as more demos accumulated — `cue` and `answer` are the repeated "
             "template / label bytes (format copying, label prior), `passage`/`question`/`body` are "
             "new content each time (generic context benefit).\n")
    out = {}
    for t in ("boolq", "arc_easy", "piqa", "hellaswag", "winogrande"):
        tab = {}
        for m in MODELS:
            p = root / DIR[m] / t / "posloss_k5_s1234.jsonl"
            if not p.exists():
                continue
            rows = [json.loads(l) for l in open(p)]
            rows = [r for r in rows if not r.get("trunc")]
            agg = {}
            for r in rows:
                for s in r["segs"]:
                    lab = s["lab"]
                    if lab in ("eval_ctx", "eval_answer"):
                        key = (lab, "eval")
                    else:
                        key = (lab, s["demo"])
                    keys = [key]
                    if lab in ("passage", "question", "body", "cue"):
                        keys.append(("text", s["demo"]))  # tokenization-robust: whole demo minus answer/delim
                    for kk in keys:
                        a = agg.setdefault(kk, [0.0, 0, 0, 0])
                        a[0] += s["nll"]
                        a[1] += s["bytes"]
                        a[2] += s["straddle"]
                        a[3] += s["ntok"]
            tab[m] = {k: v[0] / max(v[1], 1) / math.log(2) for k, v in agg.items()}
            for lab in {k[0] for k in agg}:
                ks = [k for k in agg if k[0] == lab]
                tab[m][("_strad", lab)] = sum(agg[k][2] for k in ks) / max(sum(agg[k][3] for k in ks), 1)
            tab[m]["_n"] = len(rows)
        if not tab:
            continue
        labs = [l for l in ("passage", "question", "body", "cue", "text", "answer", "delim")
                if any((l, 0) in tab[m] for m in tab)]
        L.append(f"### {SHORT[t]} (n={', '.join(f'{NAME[m]} {tab[m]['_n']}' for m in tab)})\n")
        L.append("| segment | model | d0 | d1 | d2 | d3 | d4 | rel d4/d0 | eval item | straddling tok |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for lab in labs:
            for m in tab:
                vals = [tab[m].get((lab, d)) for d in range(5)]
                if vals[0] is None:
                    continue
                ev = tab[m].get(("eval_answer", "eval")) if lab == "answer" else None
                rel = vals[4] / vals[0] if vals[0] and vals[4] is not None else float("nan")
                L.append(f"| {lab} | {NAME[m]} | " + " | ".join(f"{v:.3f}" if v is not None else "—" for v in vals)
                         + f" | {rel:.3f} | " + (f"{ev:.3f}" if ev is not None else "")
                         + f" | {tab[m].get(('_strad', lab), 0):.1%} |")
        L.append("")
        out[t] = {m: {f"{k[0]}:{k[1]}": v for k, v in tab[m].items() if k != "_n"} for m in tab}
        L.append("`straddling tok` = share of the segment's tokens that start before it (BPE merged across "
                 "the boundary, e.g. `?\\n`); always 0 for byte models.\n")
    return out


# ------------------------------------------------------------------------ test 4 --
def test4(root, L):
    L.append("## Test 4 — what in the demonstrations does each model use?\n")
    L.append("5-shot seed 1234, demos perturbed, eval doc untouched. `kept` = (acc_variant − acc_0shot) "
             "/ (acc_gold5 − acc_0shot): share of the few-shot gain that survives. randlabel = uniformly "
             "random demo answers; wronglabel = every demo answer wrong; typo = ~8% char typos in demo "
             "questions.\n")
    variants = ["gold", "randlabel", "wronglabel", "typo"]
    L.append("| model | task | 0-shot | " + " | ".join(variants) + " | kept rand | kept wrong | kept typo |")
    L.append("|---|---|---|" + "---|" * (len(variants) + 3))
    agg = {}
    for m in MODELS:
        for t in TASKS + ["5-bench"]:
            if t == "5-bench":
                if m not in agg or len(agg[m]) < 5:
                    continue
                vals = {v: np.mean([agg[m][tt][v] for tt in BENCH5]) for v in ["k0"] + variants}
            else:
                vals = {}
                v0 = vec(root, m, t, "k0_s1234_gold")
                if v0 is None:
                    continue
                vals["k0"] = v0.mean() * 100
                for v in variants:
                    x = vec(root, m, t, f"k5_s1234_{v}")
                    vals[v] = x.mean() * 100 if x is not None else float("nan")
                if t in BENCH5:
                    agg.setdefault(m, {})[t] = vals
            g = vals["gold"] - vals["k0"]
            kept = lambda v: (vals[v] - vals["k0"]) / g if abs(g) > 1e-9 else float("nan")
            L.append(f"| {NAME[m]} | {SHORT.get(t, t)} | {vals['k0']:.1f} | " + " | ".join(f"{vals[v]:.1f}" for v in variants)
                     + f" | {kept('randlabel'):.2f} | {kept('wronglabel'):.2f} | {kept('typo'):.2f} |")
    L.append("")
    # paired: drop from gold under each perturbation, and its DiD vs Llama
    L.append("### Paired drop from gold demos (pp, 5-bench, 95% CI)\n")
    L.append("| variant | " + " | ".join(NAME[m] for m in MODELS) + " | root_greedy − Llama | AU-Net2 − Llama |")
    L.append("|---|" + "---|" * (len(MODELS) + 2))
    for v in ("randlabel", "wronglabel", "typo"):
        cells, diffs = [], {}
        for m in MODELS:
            d = {}
            for t in BENCH5:
                a, b = vec(root, m, t, f"k5_s1234_{v}"), vec(root, m, t, "k5_s1234_gold")
                if a is None or b is None:
                    break
                d[t] = a - b
            if len(d) < 5:
                cells.append("—"); continue
            diffs[m] = d
            p, bs = paired_stat(d, BENCH5)
            cells.append(fmt_ci(p, *ci(bs)))
        for m in ("root_greedy", "aunet2"):
            if m in diffs and "llama" in diffs:
                d = {t: diffs[m][t] - diffs["llama"][t] for t in BENCH5}
                p, bs = paired_stat(d, BENCH5)
                cells.append(fmt_ci(p, *ci(bs)))
            else:
                cells.append("—")
        L.append(f"| {v} | " + " | ".join(cells) + " |")
    L.append("")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/path/to/workspace/AUNet/reports/fewshot_probe")
    ap.add_argument("--out", default=None)
    ap.add_argument("--byte_suffix", default="", help="e.g. _vnfix: read byte models from <model>_vnfix")
    ap.add_argument("--dir", action="append", default=[],
                    help="per-model override, e.g. --dir root_greedy=root_greedy_vnfix (after --byte_suffix)")
    ap.add_argument("--title", default=None)
    args = ap.parse_args()
    for m in ("root_greedy", "aunet2"):
        DIR[m] = m + args.byte_suffix
    for kv in args.dir:
        m, d = kv.split("=")
        DIR[m] = d
    root = Path(args.root)
    tag = args.title or (args.byte_suffix.strip("_") if args.byte_suffix else "")
    L = [f"# Few-shot probe: Llama 1.8B vs byte models (1.3B){' — ' + tag if tag else ''}\n",
         "Model dirs: " + ", ".join(f"{NAME[m]} = `{DIR[m]}/`" for m in MODELS) + "\n",
         "Generated by `apps/aunet/fewshot_probe_analyze.py` from `fewshot_probe.py` outputs. "
         "Prompts reproduce lm-eval exactly for gold demos (asserted).\n"]
    _, t1 = test1(root, L)
    boolq_bias(root, L)
    pl = posloss(root, L)
    test4(root, L)
    text = "\n".join(L)
    out = Path(args.out) if args.out else root / "REPORT.md"
    out.write_text(text)
    (out.with_suffix(".json")).write_text(json.dumps({"test1": t1, "posloss": pl}, indent=1, default=float))
    print(text)


if __name__ == "__main__":
    main()
