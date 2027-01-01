"""Realistic-typo robustness for OTHER downstream MC benchmarks (generalizes eval_typo.py).

eval_typo.py noises HellaSwag's ``query``; this module applies the SAME 8 typo strategies
(4 ops x {char, word} severity, deterministic per-doc seeding) to the question/context field of
boolq / piqa / arc_easy / arc_challenge. Loglikelihood scoring is inherited unchanged from each
stock task, so the metric matches the clean task (acc for boolq, acc_norm for piqa/arc).

Sentinel ``<task>_typo`` -> 8 ConfigurableTasks ``<task>_typo_<strategy>`` + aggregate
``<task>_typo_avg``. WinoGrande is intentionally excluded (its ``_`` blank marker is fragile under
char/word edits and would corrupt the fill-in mechanic).

Usage: put e.g. ``boolq_typo`` in harness.tasks (+ clean ``boolq`` for the within-run baseline).

``<task>_typoboth`` (hellaswag / arc_easy / arc_challenge / piqa) -> 8 tasks ``<task>_typoboth_<strategy>`` that
apply the same typo strategy to the question/context field AND to every answer option, mirroring the "both"
target of eval_noise.py. The context edit uses the same seed as ``<task>_typo`` (field 0), so the perturbed
context is byte-identical to the question-only variant; option j uses field 1 + j, as in eval_noise.py. BoolQ
has no both variant: its yes/no options cannot be edited without changing the label.
"""
import copy, random
from typing import Callable, Dict, List

from apps.aunet.eval_typo import _NOISE_FNS, STRATEGIES, _STRATEGY_CODE
from apps.aunet.eval_noise import _seed

# task -> (field to noise, metric key for aggregation)
TASK_SPEC: Dict[str, Dict[str, str]] = {
    "boolq":         {"field": "passage",  "metric": "acc,none"},
    "piqa":          {"field": "goal",     "metric": "acc_norm,none"},
    "arc_easy":      {"field": "question", "metric": "acc_norm,none"},
    "arc_challenge": {"field": "question", "metric": "acc_norm,none"},
    # WinoGrande was excluded here originally: its prompt field ``sentence`` carries a single "_"
    # blank that lm-eval splits on to build the per-option prefixes, and a character edit landing on
    # that "_" silently makes the task unanswerable rather than merely noisy. It is supported now via
    # ``protect``, which perturbs the two halves around the blank and rejoins on a pristine marker.
    "winogrande":    {"field": "sentence", "metric": "acc,none", "protect": "_"},
}
SENTINELS = {f"{t}_typo": t for t in TASK_SPEC}


def _make_process_docs(base_process_docs, field: str, strategy: str, base_seed: int,
                      protect: str = ""):
    """process_docs that applies ``strategy`` typo noise to ``field``.

    ``protect`` names a structural marker that must survive untouched (WinoGrande's "_" blank).
    The field is split on it, each side is perturbed with its own stream, and the marker is put
    back verbatim -- so the edit distribution is unchanged but the task stays well-posed.
    """
    noise_fn = _NOISE_FNS[strategy]
    scode = _STRATEGY_CODE[strategy]

    def process_docs(dataset):
        if base_process_docs is not None:
            dataset = base_process_docs(dataset)

        def _noise(doc, idx):
            if field not in doc or not isinstance(doc[field], str):
                return {}
            text = doc[field]
            if protect and protect in text:
                head, _m, tail = text.partition(protect)
                head = noise_fn(head, random.Random(_seed(base_seed, idx, scode, 0)))
                tail = noise_fn(tail, random.Random(_seed(base_seed, idx, scode, 1)))
                return {field: head + protect + tail}
            return {field: noise_fn(text, random.Random(_seed(base_seed, idx, scode, 0)))}

        return dataset.map(_noise, with_indices=True)

    return process_docs


def variant_name(task: str, strategy: str) -> str:
    return f"{task}_typo_{strategy}"


# task -> (context field after the stock process_docs, how the answer options are stored, metric)
BOTH_SPEC: Dict[str, Dict[str, str]] = {
    "hellaswag":     {"field": "query",    "choices": "list", "metric": "acc_norm,none"},
    "arc_easy":      {"field": "question", "choices": "arc",  "metric": "acc_norm,none"},
    "arc_challenge": {"field": "question", "choices": "arc",  "metric": "acc_norm,none"},
    "piqa":          {"field": "goal",     "choices": "piqa", "metric": "acc_norm,none"},
}
# Region split: ``<task>_typoctx`` edits only the context and ``<task>_typoopt`` only the answer options.
# Both reuse the ``typoboth`` seeds, so typoctx's context and typoopt's options are byte-identical to the
# corresponding halves of typoboth; together the three decompose the both-region Typo axis.
REGIONS = ("both", "ctx", "opt")
BOTH_SENTINELS = {f"{t}_typo{r}": (t, r) for t in BOTH_SPEC for r in REGIONS}


def both_variant_name(task: str, strategy: str, region: str = "both") -> str:
    return f"{task}_typo{region}_{strategy}"


def _make_process_docs_both(base_process_docs, task: str, strategy: str, base_seed: int, region: str = "both"):
    """process_docs that applies ``strategy`` to the context field (seed field 0, as the question-only
    variant) and to each answer option j (seed field 1 + j, as eval_noise.py's "both" target).
    ``region`` = "ctx" / "opt" keeps only the context / option edits (same seeds)."""
    noise_fn = _NOISE_FNS[strategy]
    scode = _STRATEGY_CODE[strategy]
    field, kind = BOTH_SPEC[task]["field"], BOTH_SPEC[task]["choices"]

    def opt(text, idx, j):
        return noise_fn(text, random.Random(_seed(base_seed, idx, scode, 1 + j)))

    def process_docs(dataset):
        if base_process_docs is not None:
            dataset = base_process_docs(dataset)

        def _noise(doc, idx):
            up = {} if region == "opt" else {field: noise_fn(doc[field], random.Random(_seed(base_seed, idx, scode, 0)))}
            if region == "ctx":
                return up
            if kind == "list":
                up["choices"] = [opt(c, idx, j) for j, c in enumerate(doc["choices"])]
            elif kind == "arc":
                up["choices"] = {**doc["choices"], "text": [opt(c, idx, j) for j, c in enumerate(doc["choices"]["text"])]}
            else:
                for j, k in enumerate(("sol1", "sol2")):
                    up[k] = opt(doc[k], idx, j)
            return up

        return dataset.map(_noise, with_indices=True)

    return process_docs


def build_typo_both_tasks(task: str, base_seed: int = 0, region: str = "both") -> List:
    from lm_eval.tasks import TaskManager
    from lm_eval.api.task import ConfigurableTask

    base_task = TaskManager().load(task)["tasks"][task]
    base_dict = base_task.config.to_dict()
    base_process_docs = base_task.config.process_docs
    callables = {k: getattr(base_task.config, k) for k in base_dict
                 if callable(getattr(base_task.config, k, None))}
    out = []
    for strategy in STRATEGIES:
        cfg = copy.deepcopy(base_dict)
        cfg.update(callables)
        cfg["task"] = both_variant_name(task, strategy, region)
        cfg["process_docs"] = _make_process_docs_both(base_process_docs, task, strategy, base_seed, region)
        out.append(ConfigurableTask(config=cfg))
    return out


def build_typo_ds_tasks(task: str, base_seed: int = 0) -> List:
    from lm_eval.tasks import TaskManager
    from lm_eval.api.task import ConfigurableTask

    field = TASK_SPEC[task]["field"]
    protect = TASK_SPEC[task].get("protect", "")
    base_task = TaskManager().load(task)["tasks"][task]
    base_dict = base_task.config.to_dict()
    base_process_docs = base_task.config.process_docs

    # deepcopy stringifies callable config fields (WinoGrande defines doc_to_text/doc_to_choice/
    # doc_to_target as functions); restore them or ConfigurableTask ast.literal_eval's the source.
    # to_dict() already stringifies these fields; the live functions are config ATTRIBUTES.
    callables = {k: getattr(base_task.config, k) for k in base_dict
                 if callable(getattr(base_task.config, k, None))}
    out = []
    for strategy in STRATEGIES:
        cfg = copy.deepcopy(base_dict)
        cfg.update(callables)
        cfg["task"] = variant_name(task, strategy)
        cfg["process_docs"] = _make_process_docs(base_process_docs, field, strategy,
                                                 base_seed, protect)
        out.append(ConfigurableTask(config=cfg))
    return out


def expand_typo_ds_tasks(tasks, base_seed: int = 0):
    """Replace any ``<task>_typo`` sentinel (boolq/piqa/arc_easy/arc_challenge) with its 8 variants."""
    if not tasks:
        return tasks
    expanded = []
    for t in tasks:
        if isinstance(t, str) and t in SENTINELS:
            expanded.extend(build_typo_ds_tasks(SENTINELS[t], base_seed))
        elif isinstance(t, str) and t in BOTH_SENTINELS:
            task_, region = BOTH_SENTINELS[t]
            expanded.extend(build_typo_both_tasks(task_, base_seed, region))
        else:
            expanded.append(t)
    return expanded


def summarize_typo_ds(results: dict) -> dict:
    """Per-task ``<task>_typo_avg`` (mean over the 8 present variants, task's own metric)."""
    extra = {}
    for task, spec in TASK_SPEC.items():
        mk = spec["metric"]
        scores = [results[variant_name(task, s)][mk]
                  for s in STRATEGIES
                  if isinstance(results.get(variant_name(task, s)), dict)
                  and mk in results[variant_name(task, s)]]
        if scores:
            extra[f"{task}_typo_avg"] = {mk: sum(scores) / len(scores), "n_variants": len(scores)}
    for task, spec in BOTH_SPEC.items():
        mk = spec["metric"]
        for region in REGIONS:
            rows = [results.get(both_variant_name(task, s, region)) for s in STRATEGIES]
            scores = [r[mk] for r in rows if isinstance(r, dict) and mk in r]
            if scores:
                extra[f"{task}_typo{region}_avg"] = {mk: sum(scores) / len(scores), "n_variants": len(scores)}
    return extra
