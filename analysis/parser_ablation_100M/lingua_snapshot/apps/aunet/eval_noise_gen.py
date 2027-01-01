# Copyright (c) Meta Platforms, Inc. and affiliates.
"""Generation-framed noisy HellaSwag — the mc_gen analogue of ``eval_noise.py``.

Same BLT Table-3 robustness probe (5 char-noise strategies x {prompt, completion,
both} = 15 variants), but built on the generation-framed ``hellaswag_gen`` task: the
model GENERATES the answer letter (scored by exact_match) instead of loglikelihood
acc_norm. Noise corrupts the RAW HellaSwag stem (prompt) and/or ending texts
(completion); the lettered MCQ is then rendered with the SAME deterministic choice
shuffle as clean ``hellaswag_gen`` (seeded from the un-noised stem), and the answer
letter is never corrupted.

Reuses the noise functions + deterministic seeding from ``eval_noise.py`` so the
corruption is byte-identical to the loglikelihood suite. Config usage: drop the
sentinel ``hellaswag_noise_gen`` into ``harness.tasks`` (alongside a gen-mc
include_path); ``eval.py`` expands it via ``expand_noise_tasks_gen`` and injects the
aggregate rows via ``summarize_noise_gen``.
"""

import copy
import os
import random
import sys
from typing import List

from apps.aunet.eval_noise import (
    STRATEGIES,
    TARGETS,
    _NOISE_FNS,
    _STRATEGY_CODE,
    _seed,
)

# Pull make_mcq + hs_preprocess from the shared gen-mc helpers (same shuffle as every
# other generation-framed MC task). lm-eval loads !function files by path, so the dir
# is not on sys.path by default — add it here. Resolve RELATIVE TO THE REPO (this file is
# apps/aunet/eval_noise_gen.py) so it works on any node (B200 / gpu-node), not a hardcoded
# absolute path.
_GEN_MC_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "eval_tasks", "gen_mc",
)
if _GEN_MC_DIR not in sys.path:
    sys.path.insert(0, _GEN_MC_DIR)
from gen_mc_helpers import hs_preprocess, make_mcq  # noqa: E402

NOISE_SENTINEL_GEN = "hellaswag_noise_gen"
NOISE_BASE_TASK_GEN = "hellaswag_gen"

_QUESTION = "Which is the most plausible continuation?"


def variant_name(strategy: str, target: str) -> str:
    return f"{NOISE_SENTINEL_GEN}_{strategy}_{target}"


def _make_process_docs_gen(strategy: str, target: str, base_seed: int):
    """process_docs that noises the raw HellaSwag fields then renders the lettered
    MCQ via make_mcq (shuffle seeded from the UN-noised stem so positions match the
    clean hellaswag_gen run; the gold letter is never corrupted)."""
    noise_fn = _NOISE_FNS[strategy]
    scode = _STRATEGY_CODE[strategy]
    noise_prompt = target in ("prompt", "both")
    noise_completion = target in ("completion", "both")

    def process_docs(dataset):
        def _doc(doc, idx):
            ctx = doc["ctx_a"] + " " + doc["ctx_b"].capitalize()
            stem = hs_preprocess(doc["activity_label"] + ": " + ctx)
            choices = [hs_preprocess(e) for e in doc["endings"]]
            label = doc["label"]
            gold = int(label) if str(label).strip() != "" else 0
            seed_text = stem  # capture BEFORE noising -> shuffle == clean hellaswag_gen
            if noise_prompt:
                rng = random.Random(_seed(base_seed, idx, scode, 0))
                stem = noise_fn(stem, rng)
            if noise_completion:
                choices = [
                    noise_fn(c, random.Random(_seed(base_seed, idx, scode, 1 + j)))
                    for j, c in enumerate(choices)
                ]
            return make_mcq(stem, choices, gold, seed_text=seed_text, question=_QUESTION)

        return dataset.map(_doc, with_indices=True)

    return process_docs


def build_noised_hellaswag_gen_tasks(base_seed: int = 0, include_path=None) -> List:
    """Build the 15 noised hellaswag_gen ConfigurableTask objects, cloned from the
    custom ``hellaswag_gen`` task (so the generate_until / exact_match scoring path is
    identical) with process_docs swapped for the noised renderer."""
    from lm_eval.api.task import ConfigurableTask
    from lm_eval.tasks import TaskManager

    tm = TaskManager(include_path=include_path) if include_path else TaskManager()
    base_task = tm.load(NOISE_BASE_TASK_GEN)["tasks"][NOISE_BASE_TASK_GEN]
    base_dict = base_task.config.to_dict()

    tasks = []
    for strategy in STRATEGIES:
        for target in TARGETS:
            cfg = copy.deepcopy(base_dict)
            cfg["task"] = variant_name(strategy, target)
            cfg["process_docs"] = _make_process_docs_gen(strategy, target, base_seed)
            # Few-shot must be LOW here: the char-noise (esp. antspeak ~3x, repeat +20%)
            # inflates each exemplar, and the byte model's RoPE limit is 8192 bytes / 3200
            # patches. 10-shot noised prompts overflow that -> CUDA device-side assert. 1-shot
            # keeps a noised exemplar for format priming while staying well within context.
            cfg["num_fewshot"] = 1
            tasks.append(ConfigurableTask(config=cfg))
    return tasks


def expand_noise_tasks_gen(tasks, base_seed: int = 0, include_path=None):
    """Replace the ``hellaswag_noise_gen`` sentinel with the 15 noised gen tasks.
    No-op if the sentinel is absent. Returns the (possibly unchanged) list."""
    if not tasks or NOISE_SENTINEL_GEN not in tasks:
        return tasks
    expanded = []
    for t in tasks:
        if t == NOISE_SENTINEL_GEN:
            expanded.extend(build_noised_hellaswag_gen_tasks(base_seed, include_path))
        else:
            expanded.append(t)
    return expanded


_METRIC_KEY = "exact_match,get-letter"


def summarize_noise_gen(results: dict) -> dict:
    """BLT-style aggregates over the gen variants (mean exact_match):
    ``hellaswag_noise_gen_avg`` and per-strategy ``hellaswag_noise_gen_<strategy>``."""
    extra = {}
    all_scores = []
    for strategy in STRATEGIES:
        per_strategy = []
        for target in TARGETS:
            row = results.get(variant_name(strategy, target))
            if isinstance(row, dict) and _METRIC_KEY in row:
                per_strategy.append(row[_METRIC_KEY])
        if per_strategy:
            extra[f"{NOISE_SENTINEL_GEN}_{strategy}"] = {
                _METRIC_KEY: sum(per_strategy) / len(per_strategy),
                "n_variants": len(per_strategy),
            }
            all_scores.extend(per_strategy)
    if all_scores:
        extra[f"{NOISE_SENTINEL_GEN}_avg"] = {
            _METRIC_KEY: sum(all_scores) / len(all_scores),
            "n_variants": len(all_scores),
        }
    return extra
