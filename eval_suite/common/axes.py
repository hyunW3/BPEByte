"""Shared evaluation axes for byte-level models, parameterized by an LM harness.

Every function takes an `lm` object that implements:
    loglikelihood / generate_until   (the lm-eval `LM` interface), and
    score_pairs(list[(ctx, cont)])   -> list[(sum_logprob, is_greedy)]   (greedy == exact-match)
    .batch_size

so the *identical* task set, perturbations, and dumped pairs from the AU-Net repo
score H-Net and BLT on byte-identical prompts. Only the harness (model forward)
and the throughput/param benches differ per family.
"""
import math
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # eval_suite root
import paths  # noqa: E402
sys.path.insert(0, paths.LINGUA)  # AU-Net perturbation code (apps.aunet.eval_*)

from . import compat  # noqa: F401,E402  (applies lm-eval shims on import)
from lm_eval import simple_evaluate  # noqa: E402


# ------------------------------------------------------------------ downstream --
def downstream(lm, tasks, num_fewshot=0, limit=None, include_path=None):
    """n-shot accuracy per task + the paper's 5-/6-/7-task averages."""
    tm = compat.safe_task_manager(include_path) if include_path else None
    res = simple_evaluate(lm, tasks=tasks, num_fewshot=num_fewshot, task_manager=tm,
                          limit=limit, log_samples=False, bootstrap_iters=0)["results"]
    out = {"num_fewshot": num_fewshot, "per_task": {}}
    for t in tasks:
        k = t if t in res else next((x for x in res if x.startswith(t)), None)
        if not k:
            continue
        m = paths.METRIC.get(t, "acc")
        out["per_task"][t] = round(100 * res[k].get(f"{m},none", res[k].get(m, 0)), 2)
    got = out["per_task"]
    a5 = [got[t] for t in paths.TASKS_5 if t in got]
    if a5:
        out["avg5"] = round(st.mean(a5), 2)
    return out


# ------------------------------------------------------------------ robustness --
def noise(lm, limit=500):
    from apps.aunet.eval_noise import expand_noise_tasks, summarize_noise
    tlist = expand_noise_tasks(["hellaswag", "hellaswag_noise", "arc_easy", "arc_easy_noise"])
    res = simple_evaluate(lm, tasks=tlist, num_fewshot=0, task_manager=compat.safe_task_manager(),
                          limit=limit, log_samples=False, bootstrap_iters=0)["results"]
    res.update(summarize_noise(res))
    def acc(k): return res.get(k, {}).get("acc_norm,none", res.get(k, {}).get("acc_norm"))
    d = {}
    for base in ("hellaswag", "arc_easy"):
        c, n = acc(base), acc(f"{base}_noise_avg")
        d[base] = {"clean": c, "noise": n, "delta": 100 * (n - c) if (c and n) else None}
    deltas = [v["delta"] for v in d.values() if v["delta"] is not None]
    return {"per_task": d, "delta_mean": st.mean(deltas) if deltas else None}


def typo(lm, limit=500):
    from apps.aunet.eval_typo import expand_typo_tasks, summarize_typo
    tlist = expand_typo_tasks(["hellaswag", "hellaswag_typo"])
    res = simple_evaluate(lm, tasks=tlist, num_fewshot=0, task_manager=compat.safe_task_manager(),
                          limit=limit, log_samples=False, bootstrap_iters=0)["results"]
    res.update(summarize_typo(res))
    def acc(k): return res.get(k, {}).get("acc_norm,none", res.get(k, {}).get("acc_norm"))
    c, ty = acc("hellaswag"), acc("hellaswag_typo_avg")
    return {"hellaswag": {"clean": c, "typo": ty, "delta": 100 * (ty - c) if (c and ty) else None}}


def despace(lm, limit=500, endpoint_only=True):
    """Whitespace-removal drop, macro-averaged over the 5 MC tasks.
    endpoint_only: only clean + 100%-removal (the Table cell); else the full p-grid figure."""
    import os
    os.environ["DESPACE_ANSWER"] = "1"; os.environ["DESPACE_FULL"] = "1"
    if endpoint_only:
        os.environ.setdefault("DESPACE_PROBS", "")
    from apps.aunet.eval_despace_mc import run_despace_mc
    res = run_despace_mc(lm.loglikelihood, limit=limit)
    deltas = {}
    for t in paths.TASKS_5:
        c = res.get(f"despace_mc_{t}_clean", {}).get("acc")
        a = (res.get(f"despace_mc_{t}_all100") or res.get(f"despace_mc_{t}_despaceall") or {}).get("acc")
        if c is not None and a is not None:
            deltas[t] = 100 * (a - c)
    return {"per_task_delta": deltas, "delta_macro": st.mean(deltas.values()) if deltas else None,
            "raw": res if not endpoint_only else None}


# -------------------------------------------------- exact-match on dumped pairs --
def _score_cells(lm, pairs_path):
    """Score every (prompt, ' '+value) pair, grouped by cell -> {cell: exact_match}."""
    import json
    from collections import defaultdict
    recs = [json.loads(l) for l in open(pairs_path)]
    by = defaultdict(list)
    for r in recs:
        by[r["cell"]].append((r["prompt"], " " + r["values"][0]))
    return {cell: st.mean(1 if g else 0 for _lp, g in lm.score_pairs(ps)) for cell, ps in by.items()}


def formatted_string(lm, pairs_path=None):
    """S-NIAH-3 UUID recall = mean exact-match over the four length cells."""
    cells = _score_cells(lm, pairs_path or paths.SNIAH3_PAIRS)
    return {"per_cell": cells, "mean": round(st.mean(cells.values()), 4)}


def retrieval(lm, pairs_path=None):
    """NoLiMa (literal/paraphrase, mean over 1/2/4k) + MK-NIAH mean, on identical prompts."""
    cells = _score_cells(lm, pairs_path or paths.PROBE_PAIRS)
    lit = [v for c, v in cells.items() if "literal" in c]
    par = [v for c, v in cells.items() if "paraphrase" in c]
    mk = [v for c, v in cells.items() if "mkniah" in c]
    return {"per_cell": {k: round(v, 3) for k, v in cells.items()},
            "nolima_literal": round(st.mean(lit), 3) if lit else None,
            "nolima_paraphrase": round(st.mean(par), 3) if par else None,
            "mkniah_mean": round(st.mean(mk), 3) if mk else None}


# ------------------------------------------------------------------------ CUTE --
def cute(lm, limit=None):
    """CUTE character understanding: exact-match per subtask + 14-subtask average (generative)."""
    res = simple_evaluate(lm, tasks=paths.CUTE_14, num_fewshot=0,
                          task_manager=compat.safe_task_manager(paths.CUTE_TASKS),
                          limit=limit, log_samples=False, bootstrap_iters=0)["results"]
    per = {}
    for t in paths.CUTE_14:
        k = t if t in res else next((x for x in res if x.startswith(t)), None)
        if k:  # CUTE applies an extract-quote filter, so the key is exact_match,<filter>
            em = next((res[k][mk] for mk in res[k]
                       if mk.startswith("exact_match,") and "stderr" not in mk), 0)
            per[t] = round(100 * em, 2)
    return {"per_subtask": per, "avg": round(st.mean(per.values()), 2) if per else None}


# ------------------------------------------------------------------------- BPB --
def bpb(lm, windows_path=None):
    """Byte-normalized BPB on the shared held-out windows (ctx='' , cont=window)."""
    import json
    wins = [json.loads(l) for l in open(windows_path or paths.BPB_WINDOWS)]
    total_lp = sum(lp for lp, _g in lm.score_pairs([("", w["text"]) for w in wins]))
    total_bytes = sum(w["n_bytes"] for w in wins)
    return {"n_windows": len(wins), "total_bytes": total_bytes,
            "bpb": round((-total_lp) / (math.log(2) * total_bytes), 4)}
