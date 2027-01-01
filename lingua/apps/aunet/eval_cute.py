# Copyright (c) Meta Platforms, Inc. and affiliates.
"""CUTE character-understanding suite — the character-awareness half of BLT Table 3.

CUTE (Edman et al. 2024, "CUTE: Measuring LLMs' Understanding of Their Tokens";
the `leukas/cute` HF dataset) is 14 character-manipulation subtasks, 1000 examples
each, used by BLT (Table 3) and the AU-Net robustness suite to show that a
byte/char model "sees" letters that BPE tokens hide. Each example is a
self-contained prompt (its own 4 in-context demos + a `Question:` line) with a gold
`answer`; the model GENERATES the answer and it is exact_match scored.

The 14 subtasks are plain `generate_until` lm-eval tasks defined as YAML in the
shared gen-mc include dir (`eval_tasks/gen_mc/cute_*.yaml`, base `_cute_common.yaml`)
— no Python task-building needed, since CUTE is a static dataset with no per-doc
shuffle/rendering. This module only provides:

  * a ``cute`` sentinel that expands to the 14 ``cute_<split>`` task NAMES, so a
    config lists one token instead of fourteen, and
  * ``summarize_cute``, which injects the BLT-style aggregates after evaluation:
    the overall ``cute_avg`` and the three CUTE category means (composition,
    orthographic similarity, sequence manipulation).

Mirrors the structure of ``eval_noise.py`` / ``eval_noise_gen.py`` (the noised-
HellaSwag half of Table 3), and wires into ``eval.py`` the same way.

Config usage — drop the sentinel into ``harness.tasks`` alongside the gen-mc
``include_path`` (the YAMLs live there):

    eval:
      harness:
        include_path: <repo>/eval_tasks/gen_mc
        tasks: [cute]                 # -> 14 cute_<split> tasks + aggregate rows
"""

from typing import List

# Sentinel a config places in harness.tasks to request the whole suite.
CUTE_SENTINEL = "cute"

# The 14 CUTE splits, grouped by category exactly as CUTE/BLT report them.
# Order is fixed so the aggregate average is reproducible.
COMPOSITION = ["spell", "spell_inverse", "contains_char", "contains_word"]
ORTHOGRAPHIC = ["orth", "sem"]
SEQUENCE = [
    "ins_char", "ins_word", "del_char", "del_word",
    "sub_char", "sub_word", "swap_char", "swap_word",
]
SPLITS = COMPOSITION + ORTHOGRAPHIC + SEQUENCE  # all 14, in report order

# Category -> its splits, for the per-group means in summarize_cute.
GROUPS = {
    "composition": COMPOSITION,
    "orthographic": ORTHOGRAPHIC,
    "sequence": SEQUENCE,
}


def task_name(split: str) -> str:
    return f"{CUTE_SENTINEL}_{split}"


def expand_cute_tasks(tasks):
    """Replace the ``cute`` sentinel in a task list with the 14 ``cute_<split>``
    task names (resolved from YAML by the gen-mc ``include_path`` TaskManager).
    Other entries pass through unchanged. No-op if the sentinel is absent."""
    if not tasks or CUTE_SENTINEL not in tasks:
        return tasks
    expanded: List[str] = []
    for t in tasks:
        if t == CUTE_SENTINEL:
            expanded.extend(task_name(s) for s in SPLITS)
        else:
            expanded.append(t)
    return expanded


_METRIC_KEY = "exact_match,extract-quote"


def summarize_cute(results: dict) -> dict:
    """Compute BLT/CUTE-style aggregates from a results dict keyed by task name.

    Returns extra rows to merge into ``results``:
      - ``cute_avg``            : mean exact_match over all present subtasks
      - ``cute_<group>``        : mean over that category's subtasks, one per
                                  {composition, orthographic, sequence}
    Subtasks absent from ``results`` are skipped (e.g. when a subset was run), and
    each aggregate records ``n_subtasks`` so partial runs are not mistaken for full.
    """
    extra = {}
    all_scores = []
    for group, splits in GROUPS.items():
        scores = []
        for split in splits:
            row = results.get(task_name(split))
            if isinstance(row, dict) and _METRIC_KEY in row:
                scores.append(row[_METRIC_KEY])
        if scores:
            extra[f"{CUTE_SENTINEL}_{group}"] = {
                _METRIC_KEY: sum(scores) / len(scores),
                "n_subtasks": len(scores),
            }
            all_scores.extend(scores)
    if all_scores:
        extra[f"{CUTE_SENTINEL}_avg"] = {
            _METRIC_KEY: sum(all_scores) / len(all_scores),
            "n_subtasks": len(all_scores),
        }
    return extra
