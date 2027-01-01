"""Despace robustness eval — strip the spaces out of the MC prompt (e.g. "I have a boy" -> "Ihaveaboy").

Companion to eval_pbp_mc.py (Experiment B). Where PBP shifts ONE boundary space, this removes ALL
intra-line spaces/tabs from the prompt *context*, leaving the answer choices and the "\\nAnswer:" cue
intact. For a byte/char model the run-together text is just a few missing space-bytes; for a BPE model
it re-tokenizes the whole prompt into a very different token sequence -> the clean-vs-despace acc /
acc_norm gap is the space-robustness signal (a stronger cousin of the boundary-shift PBP).

Applied to arc_easy + hellaswag (the two space-heavy MC benchmarks). Reuses the general
(context, choices, gold) item builder and the _Req loglikelihood contract from eval_pbp_mc, so it runs
unchanged on AU-Net 2 / BPEByte / Llama.

Protocol (direct loglikelihood scoring, same _Req contract as eval_pbp_mc.py):

    clean   : context = "<question>\\nAnswer:"                    , continuation = " <option>"
    despace : context = despaced("<question>")+"\\nAnswer:"       , continuation = " <option>"  (UNCHANGED)

Only the context changes, so delta_acc / delta_acc_norm are attributable purely to the prompt losing
its spaces. Both acc (raw total logprob) and acc_norm (length-normalized) are reported; acc is the
honest metric (acc_norm's per-option byte normalization is nonlinear — see eval_pbp_mc), but the
despace text-length shift is small so both are informative here.

Integration: sentinel "despace_mc" in harness.tasks; popped in launch_eval and scored via
wrap.loglikelihood (mirrors the "pbp_mc" sentinel).
"""
import logging
import os
import random
import re
from collections import defaultdict
from typing import Callable, Dict, List, Optional, Tuple

from apps.aunet.eval_pbp import _Req  # shared request shim
from apps.aunet.eval_pbp_mc import _items_from_task, _apply_limit  # general item builder

logger = logging.getLogger()

DESPACE_MC_SENTINEL = "despace_mc"

# MC benchmarks the probe targets. Overridable via env (comma-separated) so a run can score a subset
# without recomputing the expensive ones. winogrande uses an INVERSE scoring model (per-option context,
# shared continuation) and gets a dedicated builder below.
DESPACE_TASKS = os.environ.get(
    "DESPACE_TASKS", "hellaswag,arc_easy,arc_challenge,piqa,winogrande"
).split(",")

# --- GRADED despace -------------------------------------------------------
# Instead of removing ALL spaces, remove each intra-line space INDEPENDENTLY with prob p ("i have a
# boy" -> "ihave a boy"). DESPACE_PROBS sets the p ladder; for each p we build a context-only variant
# ("ctxNN") and, when DESPACE_ANSWER is on, a context+answer variant ("allNN") that also despaces the
# graded answer/option text. Removals nest across p (same per-item seed) so more p = strictly more
# corruption. Set DESPACE_FULL=1 to also include the legacy remove-all variants.
BASE_SEED = int(os.environ.get("DESPACE_SEED", "1234"))
_PROBS = [float(x) for x in os.environ.get("DESPACE_PROBS", "0.1,0.4,0.7").split(",") if x.strip()]
_ANS = os.environ.get("DESPACE_ANSWER", "1").lower() not in ("0", "false", "no", "")
# DESPACE_BITS=1 keeps each variant's per-item correctness in results.json (paired bootstrap / prefix
# re-aggregation). Off by default: it adds ~2k-long lists per variant to results and metrics logs.
_BITS = os.environ.get("DESPACE_BITS", "0").lower() not in ("0", "false", "no", "")

# variant name -> (prob, despace_context, despace_answer). Three despace regions:
#   ctxNN : context only (answer intact)
#   ansNN : answer/choices only (context intact) -- isolates answer-side despacing
#   allNN : both context and answer
VARIANT_SPEC: Dict[str, Tuple[float, bool, bool]] = {"clean": (0.0, False, False)}
for _p in _PROBS:
    _t = f"{int(round(_p * 100)):02d}"
    VARIANT_SPEC[f"ctx{_t}"] = (_p, True, False)
    if _ANS:
        VARIANT_SPEC[f"ans{_t}"] = (_p, False, True)
        VARIANT_SPEC[f"all{_t}"] = (_p, True, True)
if os.environ.get("DESPACE_FULL", "0").lower() not in ("0", "false", "no", ""):
    VARIANT_SPEC["despace"] = (1.0, True, False)
    if _ANS:
        VARIANT_SPEC["despaceans"] = (1.0, False, True)
        VARIANT_SPEC["despaceall"] = (1.0, True, True)
VARIANTS = tuple(VARIANT_SPEC.keys())

# Remove runs of spaces/tabs WITHIN a line; newlines are preserved so the "\nAnswer:" structural cue
# survives and the task stays well-posed (the corruption is "words run together", not "text collapses").
_WS = re.compile(r"[ \t]+")


def _despace(text: str) -> str:
    return "\n".join(_WS.sub("", line) for line in text.split("\n"))


def _despace_prob(text: str, p: float, rng: random.Random) -> str:
    """Drop each space/tab INDEPENDENTLY with probability p; newlines preserved."""
    if p >= 1.0:
        return _despace(text)
    return "".join("" if (ch in " \t" and rng.random() < p) else ch for ch in text)


def _winogrande_items(limit) -> List[Dict]:
    """Winogrande is INVERSE to the other MC tasks: doc_to_choice gives per-option sentence PREFIXES
    (blank filled with option1 / option2), doc_to_target is the SHARED suffix continuation, and
    doc_to_text returns the gold index. Build items as {contexts:[prefix1,prefix2], continuation:suffix,
    gold:int}. Uses the labelled validation split (test is unlabelled)."""
    from lm_eval.tasks import TaskManager
    t = TaskManager().load_task_or_group("winogrande")
    if isinstance(t, dict):
        t = t["winogrande"]
    docs = _apply_limit(list(t.validation_docs()), limit)
    items = []
    for d in docs:
        gold = t.doc_to_text(d)                 # int index (answer "1"/"2" -> 0/1)
        contexts = list(t.doc_to_choice(d))     # per-option prefixes
        cont = t.doc_to_target(d)               # shared suffix
        if isinstance(gold, int) and 0 <= gold < len(contexts) and len(contexts) >= 2 and isinstance(cont, str):
            items.append({"contexts": contexts, "continuation": cont, "gold": gold})
    return items


def _items_for(task: str, limit) -> List[Dict]:
    return _winogrande_items(limit) if task == "winogrande" else _items_from_task(task, limit)


def _build(item: Dict, variant: str, idx: int = 0) -> List[Tuple[str, str]]:
    """[(context, continuation)] per choice. The CONTEXT is despaced at prob p; the answer/option text
    is ALSO despaced when the variant's despace_answer flag is set (a leading space is always kept so
    the "Answer: X" join survives). Per-item seed makes it deterministic and nests removals across p.

    Two item shapes: standard {context, choices} -> one context, N choice-continuations;
    winogrande {contexts, continuation} -> N per-option contexts, one shared continuation."""
    p, dctx, dans = VARIANT_SPEC[variant]
    rng = random.Random(BASE_SEED + idx)

    def dsp(s: str) -> str:
        return s if p <= 0 else _despace_prob(s, p, rng)

    if "contexts" in item:                      # winogrande (inverse) shape
        o = item["continuation"]
        o = o[1:] if o.startswith(" ") else o
        oo = dsp(o) if dans else o
        pairs = []
        for ctx in item["contexts"]:
            pairs.append(((dsp(ctx) if dctx else ctx).rstrip(" "), " " + oo))
        return pairs
    base = (item.get("context") or f"Question: {item['question']}\nAnswer:").rstrip(" ")
    ctx = dsp(base) if dctx else base
    pairs = []
    for opt in item["choices"]:
        o = opt[1:] if opt.startswith(" ") else opt
        pairs.append((ctx, " " + (dsp(o) if dans else o)))
    return pairs


def _score(loglikelihood, items, label, variants=VARIANTS) -> Dict[str, dict]:
    reqs: List[_Req] = []
    layout = []
    clens: List[int] = []   # per-request continuation byte-length (for acc_norm)
    for ii, item in enumerate(items):
        for v in variants:
            pairs = _build(item, v, ii); layout.append((ii, v, len(pairs)))
            for c, k in pairs:
                reqs.append(_Req(c, k)); clens.append(max(1, len(k.encode("utf-8"))))
    out = loglikelihood(reqs)
    pos = 0
    correct = defaultdict(int); correct_norm = defaultdict(int); total = defaultdict(int)
    bits = defaultdict(list); bits_norm = defaultdict(list)   # per-item 0/1 in item order (bootstrap CI)
    for (ii, v, n) in layout:
        gold = items[ii]["gold"]
        lls = [out[pos + j][0] for j in range(n)]
        lns = [clens[pos + j] for j in range(n)]; pos += n
        pred = max(range(n), key=lambda j: lls[j])                 # acc: raw total logprob
        pred_norm = max(range(n), key=lambda j: lls[j] / lns[j])   # acc_norm: length-normalized
        correct[v] += int(pred == gold); correct_norm[v] += int(pred_norm == gold); total[v] += 1
        bits[v].append(int(pred == gold)); bits_norm[v].append(int(pred_norm == gold))
    res = {f"{label}_{v}": {"acc": correct[v] / max(total[v], 1),
                            "acc_norm": correct_norm[v] / max(total[v], 1),
                            "n": total[v]} for v in variants}
    if _BITS:
        for v in variants:
            res[f"{label}_{v}"]["bits"] = {"acc": bits[v], "acc_norm": bits_norm[v]}
    b = res.get(f"{label}_clean")
    if b:
        for v in variants:
            if v != "clean":
                res[f"{label}_{v}"]["delta_acc"] = res[f"{label}_{v}"]["acc"] - b["acc"]
                res[f"{label}_{v}"]["delta_acc_norm"] = res[f"{label}_{v}"]["acc_norm"] - b["acc_norm"]
    return res


def run_despace_mc(loglikelihood: Callable[[List[_Req]], List[Tuple[float, bool]]],
                   variants: Tuple[str, ...] = VARIANTS, limit=None) -> Dict[str, dict]:
    # `limit` (from harness.limit) takes PRIORITY: None -> 2000/task default; a set value caps each task.
    task_limit = 2000 if limit is None else limit
    results: Dict[str, dict] = {}
    for task in DESPACE_TASKS:
        try:
            results.update(_score(loglikelihood, _items_for(task, task_limit), f"despace_mc_{task}", variants))
        except Exception as e:
            logger.warning(f"despace_mc {task} failed: {e}")
    # Overall = EQUAL-weight (macro) average across the tasks: every task contributes 1/K regardless
    # of item count, so hellaswag (10k) cannot dominate arc_easy (2.4k). One row per variant.
    present = [t for t in DESPACE_TASKS
               if all(f"despace_mc_{t}_{v}" in results for v in variants)]
    if present:
        k = len(present)
        for v in variants:
            agg = {"acc": sum(results[f"despace_mc_{t}_{v}"]["acc"] for t in present) / k,
                   "acc_norm": sum(results[f"despace_mc_{t}_{v}"]["acc_norm"] for t in present) / k,
                   "n": sum(results[f"despace_mc_{t}_{v}"]["n"] for t in present), "n_strata": k}
            if v != "clean":
                agg["delta_acc"] = sum(results[f"despace_mc_{t}_{v}"]["delta_acc"] for t in present) / k
                agg["delta_acc_norm"] = sum(results[f"despace_mc_{t}_{v}"]["delta_acc_norm"] for t in present) / k
            results[f"despace_mc_avg_{v}"] = agg
    logger.info(f"DESPACE-MC variants={variants} tasks={present}")
    return results


def pop_despace_mc_sentinel(tasks) -> Tuple[list, bool]:
    if not tasks:
        return tasks, False
    remaining = [t for t in tasks if t != DESPACE_MC_SENTINEL]
    return remaining, len(remaining) != len(tasks)
