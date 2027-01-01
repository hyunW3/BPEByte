"""Prompt Boundary Problem (PBP) eval — Experiment B (MCQ adversarial prompt boundary).

Ref: Vieira et al., arXiv:2506.14123. Companion to eval_pbp.py (Experiment A, BPC). Where A
measures a continuous BPC penalty, B measures the DOWNSTREAM effect: does perturbing the
prompt/answer boundary flip multiple-choice answers?

Protocol (direct loglikelihood scoring, same _Req contract as eval_pbp.py, so it runs
unchanged on AU-Net 2 / BPEByte / Llama):

    For each MCQ item and each boundary variant, score every option's continuation and pick
    argmax total logprob (acc).

    canonical : context = "<question>\nAnswer:"  , continuation = " <option>"
    space     : context = "<question>\nAnswer: " , continuation = "<option>"   (trailing space committed)

Why ``acc`` and only the trailing-space variant: the perturbation must be IDENTICAL across
all options of an item so that, for a byte model, it shifts every option's logprob by the SAME
constant (logP(space | context)) and therefore cannot change the argmax -> delta_acc == 0
exactly. The trailing space satisfies this; a "commit the option's first character" variant does
NOT (each option commits a different char -> a per-option offset that can flip a byte model's
ranking, which would be a measurement artifact, not PBP). ``acc_norm`` is likewise avoided here:
its per-variant byte normalization is nonlinear, so it drifts across cuts even for a cut-invariant
model. Plain ``acc`` is the honest cut-invariance metric.

For a BPE model the trailing space re-tokenizes the prompt tail, which is NOT a constant offset
across options, so the ranking can flip -> delta_acc < 0. That flip is the PBP.

Integration: sentinel ``pbp_mc`` in harness.tasks; launch_eval pops it and calls run_pbp_mc
through wrap.loglikelihood (mirrors the ``pbp`` sentinel).
"""
import logging
from collections import defaultdict
import os
from typing import Callable, Dict, List, Optional, Tuple

from apps.aunet.eval_pbp import _Req  # shared request shim

logger = logging.getLogger()

PBP_MC_SENTINEL = "pbp_mc"

# Curated ARC-Easy-style MCQ items (commonsense/science). gold = index into choices.
PBP_MC_ITEMS: List[Dict] = [
    {"question": "Which gas do plants absorb from the atmosphere during photosynthesis?",
     "choices": ["Oxygen", "Carbon dioxide", "Nitrogen", "Hydrogen"], "gold": 1},
    {"question": "What is the closest planet to the Sun?",
     "choices": ["Venus", "Earth", "Mercury", "Mars"], "gold": 2},
    {"question": "Which part of a plant conducts photosynthesis?",
     "choices": ["Root", "Leaf", "Stem", "Flower"], "gold": 1},
    {"question": "What state of matter has a definite volume but no definite shape?",
     "choices": ["Solid", "Liquid", "Gas", "Plasma"], "gold": 1},
    {"question": "Which animal is a mammal?",
     "choices": ["Shark", "Dolphin", "Trout", "Octopus"], "gold": 1},
    {"question": "What force pulls objects toward the center of the Earth?",
     "choices": ["Magnetism", "Friction", "Gravity", "Tension"], "gold": 2},
    {"question": "Which of these is a renewable source of energy?",
     "choices": ["Coal", "Natural gas", "Sunlight", "Petroleum"], "gold": 2},
    {"question": "What organ pumps blood through the human body?",
     "choices": ["Lung", "Liver", "Heart", "Kidney"], "gold": 2},
    {"question": "Water freezes into ice at what temperature in Celsius?",
     "choices": ["Zero degrees", "Ten degrees", "Fifty degrees", "One hundred degrees"], "gold": 0},
    {"question": "Which tool is used to measure temperature?",
     "choices": ["Barometer", "Thermometer", "Voltmeter", "Odometer"], "gold": 1},
]

VARIANTS = ("canonical", "space")


# Corpus-scale sources: real MCQ benchmarks (built from lm-eval task docs). The trailing-space cut
# is applied to each task's OWN context (doc_to_text); canonical continuation = " "+choice (matches
# lm-eval scoring, so it reuses the seg-cache), space variant moves the space into the context.
# 2026-08-23: hardcoded -> env-var override (same pattern as DESPACE_TASKS in eval_despace_mc.py).
# Purpose: unify the base dataset of the 4 robustness axes (PBP/Noise/Typo/Despace) to HellaSwag+ARC-Easy.
# The default keeps the existing behavior, so this change alone changes nothing.
MC_TASKS = os.environ.get(
    "PBP_MC_TASKS", "arc_easy,arc_challenge,hellaswag"
).split(",")


def _apply_limit(lst: List, limit) -> List:
    """Honor lm-eval `limit`: int -> first N; float in (0,1] -> that fraction; None -> unchanged."""
    if limit is None:
        return lst
    n = max(1, int(limit * len(lst))) if isinstance(limit, float) and 0 < limit <= 1 else min(int(limit), len(lst))
    return lst[:n]


def _items_from_task(task_name: str, limit=2000) -> List[Dict]:
    from lm_eval.tasks import TaskManager
    t = TaskManager().load_task_or_group(task_name)
    if isinstance(t, dict):
        t = t[task_name]
    docs = _apply_limit(list(t.test_docs() if t.has_test_docs() else t.validation_docs()), limit)
    items = []
    for d in docs:
        ctx = t.doc_to_text(d)
        choices = list(t.doc_to_choice(d))
        gold = t.doc_to_target(d)
        if not isinstance(gold, int):                 # some tasks return the gold string
            try: gold = choices.index(gold)
            except ValueError:
                try: gold = int(gold)
                except Exception: continue
        if 0 <= gold < len(choices) and len(choices) >= 2:
            items.append({"context": ctx, "choices": choices, "gold": gold})
    return items


def _winogrande_items(limit=2000) -> List[Dict]:
    """WinoGrande is INVERSE to the other MC tasks and the generic builder above mishandles it:
    doc_to_text returns the gold INDEX (not a prompt), doc_to_choice returns per-option sentence
    PREFIXES, and doc_to_target returns the SHARED suffix continuation.

    For PBP the boundary of interest is the cut between prefix and continuation, which exists here
    exactly as in the standard shape — it is just that each option carries its own prefix. Items are
    returned as {contexts:[p1,p2], continuation:suffix, gold:int} and _build handles that shape.
    Uses the labelled validation split (test is unlabelled)."""
    from lm_eval.tasks import TaskManager
    t = TaskManager().load_task_or_group("winogrande")
    if isinstance(t, dict):
        t = t["winogrande"]
    docs = _apply_limit(list(t.validation_docs()), limit)
    items = []
    for d in docs:
        gold = t.doc_to_text(d)
        contexts = list(t.doc_to_choice(d))
        cont = t.doc_to_target(d)
        if isinstance(gold, int) and 0 <= gold < len(contexts) and len(contexts) >= 2 \
                and isinstance(cont, str):
            items.append({"contexts": contexts, "continuation": cont, "gold": gold})
    return items


def _build(item: Dict, variant: str) -> List[Tuple[str, str]]:
    """[(context, continuation)] per choice for one variant. Curated items use a 'question' field
    (-> 'Question: ...\\nAnswer:'); task-built items carry a ready 'context'."""
    # Strip any trailing space(s) the context already carries (rstrip only spaces, NOT the "\n" before
    # "Answer:"), so the boundary space is contributed solely by the variant logic below. Mirror of the
    # leading-space strip on the option: together they guarantee exactly ONE space at the cut whether
    # the stray space sits on the prompt side or the answer side.
    if "contexts" in item:          # winogrande: N prefixes, one shared continuation
        o = item["continuation"]
        o = o[1:] if o.startswith(" ") else o
        out = []
        for ctx in item["contexts"]:
            b = ctx.rstrip(" ")
            if variant == "canonical":
                out.append((b, " " + o))
            elif variant == "space":
                out.append((b + " ", o))
            else:
                raise ValueError(variant)
        return out

    base = (item.get("context") or f"Question: {item['question']}\nAnswer:").rstrip(" ")
    pairs = []
    for opt in item["choices"]:
        # If an option already carries a leading space, strip it so the boundary is exactly ONE
        # space in BOTH variants: canonical = base + " " + opt; space = (base + " ") + opt. Without
        # this, the space variant would commit a space AND keep the option's -> "  opt" (double
        # space + a phantom byte), and the two variants' total text would no longer be identical.
        o = opt[1:] if opt.startswith(" ") else opt
        if variant == "canonical":
            pairs.append((base, " " + o))
        elif variant == "space":
            pairs.append((base + " ", o))               # trailing space committed into prompt
        else:
            raise ValueError(variant)
    return pairs


def _score(loglikelihood, items, label, variants=VARIANTS) -> Dict[str, dict]:
    reqs: List[_Req] = []
    layout = []
    clens: List[int] = []   # per-request continuation byte-length (for acc_norm)
    for ii, item in enumerate(items):
        for v in variants:
            pairs = _build(item, v); layout.append((ii, v, len(pairs)))
            for c, k in pairs:
                reqs.append(_Req(c, k)); clens.append(max(1, len(k.encode("utf-8"))))
    out = loglikelihood(reqs)
    pos = 0
    correct = defaultdict(int); correct_norm = defaultdict(int); total = defaultdict(int)
    bits = defaultdict(list); bits_norm = defaultdict(list)   # per-item 0/1 in item order (PBP_BITS=1)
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
    if os.environ.get("PBP_BITS", "0").lower() not in ("0", "false", "no", ""):
        for v in variants:
            res[f"{label}_{v}"]["bits"] = {"acc": bits[v], "acc_norm": bits_norm[v]}
    b = res.get(f"{label}_canonical")
    if b:
        for v in variants:
            if v != "canonical":
                res[f"{label}_{v}"]["delta_acc"] = res[f"{label}_{v}"]["acc"] - b["acc"]
                res[f"{label}_{v}"]["delta_acc_norm"] = res[f"{label}_{v}"]["acc_norm"] - b["acc_norm"]
    return res


def run_pbp_mc(loglikelihood: Callable[[List[_Req]], List[Tuple[float, bool]]],
               items: Optional[List[Dict]] = None,
               variants: Tuple[str, ...] = VARIANTS, limit=None) -> Dict[str, dict]:
    # `limit` (from harness.limit) takes PRIORITY over the pre-cached corpus: None -> corpus-scale
    # default (2000/task, full curated set); a set value caps BOTH the curated set and each MCQ task,
    # so a quick `limit=5` debug run scores ~5 items/task instead of the whole benchmark.
    task_limit = 2000 if limit is None else limit
    results: Dict[str, dict] = {}
    # curated controlled set
    curated = items if items is not None else PBP_MC_ITEMS
    results.update(_score(loglikelihood, _apply_limit(curated, limit), "pbp_mc_curated", variants))
    # corpus-scale real MCQ benchmarks
    for task in MC_TASKS:
        try:
            # winogrande needs its own builder: the generic lm-eval path reads doc_to_text as the
            # prompt, but winogrande returns the gold index there (see _winogrande_items).
            task_items = (_winogrande_items(task_limit) if task == "winogrande"
                          else _items_from_task(task, task_limit))
            results.update(_score(loglikelihood, task_items, f"pbp_mc_{task}", variants))
        except Exception as e:
            logger.warning(f"pbp_mc {task} failed: {e}")
    # Overall = EQUAL-weight (macro) average across the MCQ tasks (strata): every task contributes
    # 1/K to acc_canonical / acc_space / delta_acc regardless of its item count, so a larger
    # benchmark (e.g. hellaswag 2000) cannot dominate a smaller one (arc_challenge). The curated
    # controlled set (pbp_mc_curated_*) is a diagnostic and is intentionally excluded from the headline.
    present = [t for t in MC_TASKS if f"pbp_mc_{t}_space" in results and f"pbp_mc_{t}_canonical" in results]
    if present:
        k = len(present)
        results["pbp_mc_avg"] = {
            "acc_canonical": sum(results[f"pbp_mc_{t}_canonical"]["acc"] for t in present) / k,
            "acc_space": sum(results[f"pbp_mc_{t}_space"]["acc"] for t in present) / k,
            "delta_acc": sum(results[f"pbp_mc_{t}_space"]["delta_acc"] for t in present) / k,
            "n": sum(results[f"pbp_mc_{t}_canonical"]["n"] for t in present),
            "n_strata": k,
        }
    logger.info(f"PBP-MC results: {results}")
    return results


def pop_pbp_mc_sentinel(tasks) -> Tuple[list, bool]:
    if not tasks:
        return tasks, False
    remaining = [t for t in tasks if t != PBP_MC_SENTINEL]
    return remaining, len(remaining) != len(tasks)
