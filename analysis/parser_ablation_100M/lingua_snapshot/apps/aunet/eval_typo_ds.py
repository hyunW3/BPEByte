"""Realistic-typo robustness for OTHER downstream MC benchmarks (generalizes eval_typo.py).

eval_typo.py noises HellaSwag's ``query``; this module applies the SAME 8 typo strategies
(4 ops x {char, word} severity, deterministic per-doc seeding) to the question/context field of
boolq / piqa / arc_easy / arc_challenge. Loglikelihood scoring is inherited unchanged from each
stock task, so the metric matches the clean task (acc for boolq, acc_norm for piqa/arc).

Sentinel ``<task>_typo`` -> 8 ConfigurableTasks ``<task>_typo_<strategy>`` + aggregate
``<task>_typo_avg``. WinoGrande is intentionally excluded (its ``_`` blank marker is fragile under
char/word edits and would corrupt the fill-in mechanic).

Usage: put e.g. ``boolq_typo`` in harness.tasks (+ clean ``boolq`` for the within-run baseline).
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
}
SENTINELS = {f"{t}_typo": t for t in TASK_SPEC}


def _make_process_docs(base_process_docs, field: str, strategy: str, base_seed: int):
    noise_fn = _NOISE_FNS[strategy]
    scode = _STRATEGY_CODE[strategy]

    def process_docs(dataset):
        if base_process_docs is not None:
            dataset = base_process_docs(dataset)

        def _noise(doc, idx):
            if field not in doc or not isinstance(doc[field], str):
                return {}
            rng = random.Random(_seed(base_seed, idx, scode, 0))
            return {field: noise_fn(doc[field], rng)}

        return dataset.map(_noise, with_indices=True)

    return process_docs


def variant_name(task: str, strategy: str) -> str:
    return f"{task}_typo_{strategy}"


def build_typo_ds_tasks(task: str, base_seed: int = 0) -> List:
    from lm_eval.tasks import TaskManager
    from lm_eval.api.task import ConfigurableTask

    field = TASK_SPEC[task]["field"]
    base_task = TaskManager().load(task)["tasks"][task]
    base_dict = base_task.config.to_dict()
    base_process_docs = base_task.config.process_docs

    out = []
    for strategy in STRATEGIES:
        cfg = copy.deepcopy(base_dict)
        cfg["task"] = variant_name(task, strategy)
        cfg["process_docs"] = _make_process_docs(base_process_docs, field, strategy, base_seed)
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
    return extra
