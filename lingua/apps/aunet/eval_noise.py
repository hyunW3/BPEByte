# Copyright (c) Meta Platforms, Inc. and affiliates.
"""
Noisy HellaSwag evaluation, reproducing the robustness probe of BLT Table 3
("BLT: Patches Scale Better Than Tokens", §6.1).

The BLT authors corrupt the HellaSwag text with five character-level noise
strategies and apply each to the *prompt*, the *completion*, or *both* as
separate tasks, reporting the average accuracy. For a byte-level model this is
the key demonstration that operating on raw bytes is robust to corruption that
shatters BPE tokenization.

This module builds the 5 x 3 = 15 noised HellaSwag task variants as lm-eval
``ConfigurableTask`` objects, cloned from the stock ``hellaswag`` task so that
scoring (multiple_choice loglikelihood -> acc_norm) is byte-for-byte the same
code path documented in ``evaluation_flow.md``. Noise is purely a task-side
text transform on ``query`` (prompt) and/or ``choices`` (completion); the model
and the generator are untouched.

Usage in a config: put the sentinel ``hellaswag_noise`` in ``harness.tasks``:

    eval:
      harness:
        tasks: [hellaswag, arc_easy, hellaswag_noise]

``eval.py`` expands the sentinel into the 15 variants via
``expand_noise_tasks`` and, after ``simple_evaluate``, injects the aggregate
rows (``hellaswag_noise_avg`` and one ``hellaswag_noise_<strategy>`` per
strategy) via ``summarize_noise``.

Noise strategies (verbatim definitions from BLT §6.1, "Noisy Data"):
  - antspeak   : "converts the entire text into uppercase, space-separated
                 characters"
  - drop       : "Randomly removes 10% of the characters from the text"
  - randomcase : "Converts 50% of the characters to uppercase and 50% to
                 lowercase randomly throughout the text"
  - repeat     : "Repeats 20% of the characters up to a maximum of four times"
  - uppercase  : "Transforms all characters in the text to uppercase"
"""

import copy
import random
from typing import Callable, Dict, List

# Sentinel task name a config can place in harness.tasks to request the suite.
NOISE_SENTINEL = "hellaswag_noise"
# Stock lm-eval task the variants are cloned from.
NOISE_BASE_TASK = "hellaswag"

# Order is fixed so the aggregate average is reproducible.
STRATEGIES = ["antspeak", "drop", "randomcase", "repeat", "uppercase"]
# Apply noise to the prompt only, the completion (choices) only, or both.
TARGETS = ["prompt", "completion", "both"]

# Integer codes used for deterministic, hash-randomization-free seeding.
_STRATEGY_CODE = {name: i for i, name in enumerate(STRATEGIES)}
_TARGET_CODE = {name: i for i, name in enumerate(TARGETS)}

# Tunable noise rates (BLT-reported defaults).
DROP_RATE = 0.10  # fraction of characters removed
REPEAT_RATE = 0.20  # fraction of characters repeated
REPEAT_MAX = 4  # a repeated character appears at most this many times total


# --------------------------------------------------------------------------- #
# Deterministic per-document seeding                                            #
# --------------------------------------------------------------------------- #
def _seed(base: int, idx: int, strategy_code: int, field: int) -> int:
    """Mix (base, doc index, strategy, field) into a stable 63-bit seed.

    Uses pure integer arithmetic only — no Python string hashing — so the same
    (base, idx, strategy, field) yields the same RNG state across processes
    regardless of PYTHONHASHSEED. ``field`` is 0 for the prompt and ``1 + j``
    for the j-th choice, keeping prompt/choice corruptions independent.
    """
    h = base & 0x7FFFFFFF
    h = (h * 1000003 + idx) & 0x7FFFFFFFFFFF
    h = (h * 31 + strategy_code) & 0x7FFFFFFFFFFF
    h = (h * 31 + field) & 0x7FFFFFFFFFFF
    return h


# --------------------------------------------------------------------------- #
# The five character-level noise functions                                     #
# --------------------------------------------------------------------------- #
def _antspeak(text: str, rng: random.Random) -> str:
    # Entire text -> uppercase, space-separated characters. Deterministic
    # (rng unused) but kept in the common signature.
    return " ".join(list(text.upper()))


def _drop(text: str, rng: random.Random) -> str:
    # Remove each character independently with probability DROP_RATE.
    return "".join(c for c in text if rng.random() >= DROP_RATE)


def _random_case(text: str, rng: random.Random) -> str:
    # Each character independently forced to upper/lower with prob 0.5.
    return "".join(c.upper() if rng.random() < 0.5 else c.lower() for c in text)


def _repeat(text: str, rng: random.Random) -> str:
    # With probability REPEAT_RATE, repeat a character so it appears a total of
    # 2..REPEAT_MAX times ("up to a maximum of four times").
    out = []
    for c in text:
        if rng.random() < REPEAT_RATE:
            out.append(c * rng.randint(2, REPEAT_MAX))
        else:
            out.append(c)
    return "".join(out)


def _uppercase(text: str, rng: random.Random) -> str:
    return text.upper()


_NOISE_FNS: Dict[str, Callable[[str, random.Random], str]] = {
    "antspeak": _antspeak,
    "drop": _drop,
    "randomcase": _random_case,
    "repeat": _repeat,
    "uppercase": _uppercase,
}


# --------------------------------------------------------------------------- #
# process_docs builder: noise the processed HellaSwag doc                       #
# --------------------------------------------------------------------------- #
def _make_process_docs(base_process_docs, strategy: str, target: str, base_seed: int):
    """Return a process_docs that runs the stock HellaSwag preprocessing, then
    applies ``strategy`` noise to the requested ``target`` field(s)."""
    noise_fn = _NOISE_FNS[strategy]
    scode = _STRATEGY_CODE[strategy]
    noise_prompt = target in ("prompt", "both")
    noise_completion = target in ("completion", "both")

    def process_docs(dataset):
        # Stock preprocessing builds {query, choices, gold} (and keeps `label`).
        if base_process_docs is not None:
            dataset = base_process_docs(dataset)

        def _noise(doc, idx):
            updates = {}
            if noise_prompt:
                rng = random.Random(_seed(base_seed, idx, scode, 0))
                updates["query"] = noise_fn(doc["query"], rng)
            if noise_completion:
                new_choices = []
                for j, choice in enumerate(doc["choices"]):
                    rng = random.Random(_seed(base_seed, idx, scode, 1 + j))
                    new_choices.append(noise_fn(choice, rng))
                updates["choices"] = new_choices
            return updates

        return dataset.map(_noise, with_indices=True)

    return process_docs


# --------------------------------------------------------------------------- #
# Public API                                                                   #
# --------------------------------------------------------------------------- #
def variant_name(strategy: str, target: str) -> str:
    return f"{NOISE_SENTINEL}_{strategy}_{target}"


def build_noised_hellaswag_tasks(base_seed: int = 0) -> List:
    """Build the 15 noised HellaSwag ConfigurableTask objects.

    Imported lazily so this module has no hard dependency on lm-eval until the
    suite is actually requested.
    """
    from lm_eval.tasks import TaskManager
    from lm_eval.api.task import ConfigurableTask

    base_task = TaskManager().load(NOISE_BASE_TASK)["tasks"][NOISE_BASE_TASK]
    base_config = base_task.config
    base_dict = base_config.to_dict()
    base_process_docs = base_config.process_docs  # the real callable

    tasks = []
    for strategy in STRATEGIES:
        for target in TARGETS:
            cfg = copy.deepcopy(base_dict)
            cfg["task"] = variant_name(strategy, target)
            # deepcopy turns the callable into its source string; restore the
            # real callable, wrapped with the noise transform.
            cfg["process_docs"] = _make_process_docs(
                base_process_docs, strategy, target, base_seed
            )
            tasks.append(ConfigurableTask(config=cfg))
    return tasks


# --------------------------------------------------------------------------- #
# ARC-Easy noise suite (same 5x3 grid cloned from the stock ``arc_easy`` task). #
# ARC-Easy has no process_docs and different fields than HellaSwag: the prompt  #
# is ``question`` (a string) and the choices are ``choices.text`` (a list), so  #
# it needs its own noise transform. Everything else (strategies, seeding,       #
# metric) is shared.                                                            #
# --------------------------------------------------------------------------- #
ARC_NOISE_SENTINEL = "arc_easy_noise"
ARC_BASE_TASK = "arc_easy"
# ARC-Challenge shares the ARC doc shape, so it reuses the same transform.
ARCC_NOISE_SENTINEL = "arc_challenge_noise"
ARCC_BASE_TASK = "arc_challenge"


def arc_variant_name(strategy: str, target: str) -> str:
    return f"{ARC_NOISE_SENTINEL}_{strategy}_{target}"


def arcc_variant_name(strategy: str, target: str) -> str:
    return f"{ARCC_NOISE_SENTINEL}_{strategy}_{target}"


def _make_process_docs_arc(base_process_docs, strategy: str, target: str, base_seed: int):
    """process_docs that noises ARC-Easy's ``question`` (prompt) and/or the
    ``choices.text`` list (completion), mirroring the HellaSwag transform."""
    noise_fn = _NOISE_FNS[strategy]
    scode = _STRATEGY_CODE[strategy]
    noise_prompt = target in ("prompt", "both")
    noise_completion = target in ("completion", "both")

    def process_docs(dataset):
        if base_process_docs is not None:
            dataset = base_process_docs(dataset)

        def _noise(doc, idx):
            updates = {}
            if noise_prompt:
                rng = random.Random(_seed(base_seed, idx, scode, 0))
                updates["question"] = noise_fn(doc["question"], rng)
            if noise_completion:
                texts = list(doc["choices"]["text"])
                new_texts = [
                    noise_fn(t, random.Random(_seed(base_seed, idx, scode, 1 + j)))
                    for j, t in enumerate(texts)
                ]
                updates["choices"] = {**doc["choices"], "text": new_texts}
            return updates

        return dataset.map(_noise, with_indices=True)

    return process_docs


def build_noised_arc_tasks(base_task: str, vname: Callable, base_seed: int = 0) -> List:
    """Build the 15 noised ConfigurableTask objects for an ARC-family task."""
    from lm_eval.tasks import TaskManager
    from lm_eval.api.task import ConfigurableTask

    task = TaskManager().load(base_task)["tasks"][base_task]
    base_config = task.config
    base_dict = base_config.to_dict()
    base_process_docs = base_config.process_docs

    tasks = []
    for strategy in STRATEGIES:
        for target in TARGETS:
            cfg = copy.deepcopy(base_dict)
            cfg["task"] = vname(strategy, target)
            cfg["process_docs"] = _make_process_docs_arc(
                base_process_docs, strategy, target, base_seed
            )
            tasks.append(ConfigurableTask(config=cfg))
    return tasks


def build_noised_arc_easy_tasks(base_seed: int = 0) -> List:
    """Build the 15 noised ARC-Easy ConfigurableTask objects."""
    return build_noised_arc_tasks(ARC_BASE_TASK, arc_variant_name, base_seed)


def build_noised_arc_challenge_tasks(base_seed: int = 0) -> List:
    """Build the 15 noised ARC-Challenge ConfigurableTask objects."""
    return build_noised_arc_tasks(ARCC_BASE_TASK, arcc_variant_name, base_seed)


# --------------------------------------------------------------------------- #
# PIQA noise suite. Doc shape is {goal, sol1, sol2, label}: the prompt is        #
# ``goal`` and the two completions are the flat ``sol1``/``sol2`` strings (not a #
# nested list like ARC), so it needs its own transform.                          #
# --------------------------------------------------------------------------- #
PIQA_NOISE_SENTINEL = "piqa_noise"
PIQA_BASE_TASK = "piqa"


def piqa_variant_name(strategy: str, target: str) -> str:
    return f"{PIQA_NOISE_SENTINEL}_{strategy}_{target}"


def _make_process_docs_piqa(base_process_docs, strategy: str, target: str, base_seed: int):
    noise_fn = _NOISE_FNS[strategy]
    scode = _STRATEGY_CODE[strategy]
    noise_prompt = target in ("prompt", "both")
    noise_completion = target in ("completion", "both")

    def process_docs(dataset):
        if base_process_docs is not None:
            dataset = base_process_docs(dataset)

        def _noise(doc, idx):
            updates = {}
            if noise_prompt and isinstance(doc.get("goal"), str):
                updates["goal"] = noise_fn(doc["goal"], random.Random(_seed(base_seed, idx, scode, 0)))
            if noise_completion:
                for j, key in enumerate(("sol1", "sol2")):
                    if isinstance(doc.get(key), str):
                        updates[key] = noise_fn(
                            doc[key], random.Random(_seed(base_seed, idx, scode, 1 + j)))
            return updates

        return dataset.map(_noise, with_indices=True)

    return process_docs


# --------------------------------------------------------------------------- #
# WinoGrande noise suite. WinoGrande is INVERSE to the other MC tasks: the doc   #
# is {sentence, option1, option2, answer} where ``sentence`` carries a single    #
# "_" blank, and lm-eval turns it into per-option PREFIXES (sentence up to "_"   #
# with the option substituted) plus one SHARED suffix continuation.              #
#                                                                               #
# So the prompt/completion split lives INSIDE ``sentence``:                      #
#     prompt      = the part before "_"  (+ the two options)                     #
#     completion  = the part after "_"                                           #
#                                                                               #
# The "_" itself must survive every perturbation -- destroying it makes          #
# doc_to_choice unable to split the sentence and the task silently ill-posed.    #
# That fragility is exactly why eval_typo_ds excluded WinoGrande; here it is     #
# handled by noising the two halves separately and re-joining on a pristine "_". #
# --------------------------------------------------------------------------- #
WINO_NOISE_SENTINEL = "winogrande_noise"
WINO_BASE_TASK = "winogrande"
_WINO_BLANK = "_"


def wino_variant_name(strategy: str, target: str) -> str:
    return f"{WINO_NOISE_SENTINEL}_{strategy}_{target}"


def _make_process_docs_winogrande(base_process_docs, strategy: str, target: str, base_seed: int):
    noise_fn = _NOISE_FNS[strategy]
    scode = _STRATEGY_CODE[strategy]
    noise_prompt = target in ("prompt", "both")
    noise_completion = target in ("completion", "both")

    def process_docs(dataset):
        if base_process_docs is not None:
            dataset = base_process_docs(dataset)

        def _noise(doc, idx):
            sent = doc.get("sentence")
            if not isinstance(sent, str) or _WINO_BLANK not in sent:
                return {}                       # no blank -> leave the doc untouched
            head, _blank, tail = sent.partition(_WINO_BLANK)
            if noise_prompt:
                head = noise_fn(head, random.Random(_seed(base_seed, idx, scode, 0)))
            if noise_completion:
                tail = noise_fn(tail, random.Random(_seed(base_seed, idx, scode, 3)))
            updates = {"sentence": head + _WINO_BLANK + tail}
            if noise_prompt:                    # options are substituted into the prompt side
                for j, key in enumerate(("option1", "option2")):
                    if isinstance(doc.get(key), str):
                        updates[key] = noise_fn(
                            doc[key], random.Random(_seed(base_seed, idx, scode, 1 + j)))
            return updates

        return dataset.map(_noise, with_indices=True)

    return process_docs


def _build_noised_generic(base_task: str, vname, make_pd, base_seed: int = 0,
                          targets=None) -> List:
    """Clone a base task into its 15 noised variants.

    deepcopy replaces every CALLABLE field of the config with its *source string*, and
    ConfigurableTask then feeds that string to ast.literal_eval and dies with a SyntaxError.
    The HellaSwag/ARC builders only ever had to restore ``process_docs``; WinoGrande also defines
    ``doc_to_text`` / ``doc_to_choice`` / ``doc_to_target`` as Python functions, so every callable
    has to be put back — otherwise the sentinel silently fails to expand.
    """
    from lm_eval.tasks import TaskManager
    from lm_eval.api.task import ConfigurableTask
    task = TaskManager().load(base_task)["tasks"][base_task]
    base_dict = task.config.to_dict()
    base_process_docs = task.config.process_docs
    # to_dict() already stringifies these fields; the live functions are config ATTRIBUTES.
    callables = {k: getattr(task.config, k) for k in base_dict
                 if callable(getattr(task.config, k, None))}
    out = []
    for strategy in STRATEGIES:
        for target in (targets or TARGETS):
            cfg = copy.deepcopy(base_dict)
            cfg.update(callables)               # restore the real callables deepcopy stringified
            cfg["task"] = vname(strategy, target)
            cfg["process_docs"] = make_pd(base_process_docs, strategy, target, base_seed)
            out.append(ConfigurableTask(config=cfg))
    return out


# --------------------------------------------------------------------------- #
# BoolQ noise suite. BoolQ's continuations are the fixed labels "no"/"yes", so   #
# there is nothing meaningful to noise on the completion side -- corrupting them #
# would change the label, not the surface form. Only the PROMPT target is built  #
# (passage + question), i.e. 5 variants instead of 15, and the metric is ``acc`` #
# (BoolQ has no length-normalised variant).                                      #
# --------------------------------------------------------------------------- #
BOOLQ_NOISE_SENTINEL = "boolq_noise"
BOOLQ_BASE_TASK = "boolq"
BOOLQ_TARGETS = ("prompt",)


def boolq_variant_name(strategy: str, target: str = "prompt") -> str:
    return f"{BOOLQ_NOISE_SENTINEL}_{strategy}_{target}"


def _make_process_docs_boolq(base_process_docs, strategy: str, target: str, base_seed: int):
    noise_fn = _NOISE_FNS[strategy]
    scode = _STRATEGY_CODE[strategy]

    def process_docs(dataset):
        if base_process_docs is not None:
            dataset = base_process_docs(dataset)

        def _noise(doc, idx):
            updates = {}
            for j, key in enumerate(("passage", "question")):
                if isinstance(doc.get(key), str):
                    updates[key] = noise_fn(
                        doc[key], random.Random(_seed(base_seed, idx, scode, j)))
            return updates

        return dataset.map(_noise, with_indices=True)

    return process_docs


def build_noised_boolq_tasks(base_seed: int = 0) -> List:
    return _build_noised_generic(BOOLQ_BASE_TASK, boolq_variant_name,
                                 _make_process_docs_boolq, base_seed,
                                 targets=BOOLQ_TARGETS)


def build_noised_piqa_tasks(base_seed: int = 0) -> List:
    return _build_noised_generic(PIQA_BASE_TASK, piqa_variant_name,
                                 _make_process_docs_piqa, base_seed)


def build_noised_winogrande_tasks(base_seed: int = 0) -> List:
    return _build_noised_generic(WINO_BASE_TASK, wino_variant_name,
                                 _make_process_docs_winogrande, base_seed)


_SENTINELS = (NOISE_SENTINEL, ARC_NOISE_SENTINEL, ARCC_NOISE_SENTINEL,
              PIQA_NOISE_SENTINEL, WINO_NOISE_SENTINEL, BOOLQ_NOISE_SENTINEL)


def expand_noise_tasks(tasks, base_seed: int = 0):
    """Replace the ``hellaswag_noise`` / ``arc_easy_noise`` /
    ``arc_challenge_noise`` sentinels in a task list with their 15 noised
    ConfigurableTask objects. Other entries pass through unchanged. No-op if no
    sentinel is present."""
    # Visual-attack sentinels (<task>_visual, mnli_badchars) live in eval_visual.
    from apps.aunet.eval_visual import expand_visual_tasks
    tasks = expand_visual_tasks(tasks, base_seed)
    if not tasks or not any(s in tasks for s in _SENTINELS):
        return tasks

    # Running all 15 in one process causes CUDA OOM. Lowering limit (2000->500) or
    # max_tokens (16384->4096) did not help: no single batch is large; memory accumulates across tasks
    # (different length distributions force a fresh flex_attention block-mask compile each time).
    # R10LR_NOISE_ONLY selects a subset of strategies so they can be split across processes.
    # When unset, behavior is exactly as before.
    import os as _os
    _only = [x for x in _os.environ.get("R10LR_NOISE_ONLY", "").split(",") if x]
    if _only:
        bad = [x for x in _only if x not in STRATEGIES]
        if bad:
            raise ValueError(f"unknown strategy {bad} in R10LR_NOISE_ONLY; valid: {STRATEGIES}")

    def _filt(built):
        if not _only:
            return built
        keep = {variant_name(st, tg) for st in _only for tg in TARGETS}
        return [t for t in built if getattr(getattr(t, "config", None), "task", None) in keep]

    expanded = []
    for t in tasks:
        if t == NOISE_SENTINEL:
            expanded.extend(_filt(build_noised_hellaswag_tasks(base_seed)))
        elif t == ARC_NOISE_SENTINEL:
            expanded.extend(build_noised_arc_easy_tasks(base_seed))
        elif t == ARCC_NOISE_SENTINEL:
            expanded.extend(build_noised_arc_challenge_tasks(base_seed))
        elif t == PIQA_NOISE_SENTINEL:
            expanded.extend(build_noised_piqa_tasks(base_seed))
        elif t == BOOLQ_NOISE_SENTINEL:
            expanded.extend(build_noised_boolq_tasks(base_seed))
        elif t == WINO_NOISE_SENTINEL:
            expanded.extend(build_noised_winogrande_tasks(base_seed))
        else:
            expanded.append(t)
    return expanded


_METRIC_KEY = "acc_norm,none"


def summarize_noise(results: dict) -> dict:
    """Compute BLT-style aggregates from a results dict keyed by task name.

    Returns extra rows to merge into ``results``:
      - ``hellaswag_noise_avg``             : mean acc_norm over all 15 variants
      - ``hellaswag_noise_<strategy>``      : mean acc_norm over that strategy's
                                              3 targets (prompt/completion/both)
    Missing variants are skipped (e.g. if only a subset was run).
    """
    extra = {}
    # (sentinel, variant-name fn, metric key, targets). WinoGrande and BoolQ report ``acc``
    # only -- reading them with acc_norm would silently drop the whole sentinel.
    specs = ((NOISE_SENTINEL, variant_name, _METRIC_KEY, TARGETS),
             (ARC_NOISE_SENTINEL, arc_variant_name, _METRIC_KEY, TARGETS),
             (ARCC_NOISE_SENTINEL, arcc_variant_name, _METRIC_KEY, TARGETS),
             (PIQA_NOISE_SENTINEL, piqa_variant_name, _METRIC_KEY, TARGETS),
             (WINO_NOISE_SENTINEL, wino_variant_name, "acc,none", TARGETS),
             (BOOLQ_NOISE_SENTINEL, boolq_variant_name, "acc,none", BOOLQ_TARGETS))
    for sentinel, vname, mkey, targets in specs:
        all_scores = []
        for strategy in STRATEGIES:
            per_strategy = []
            for target in targets:
                row = results.get(vname(strategy, target))
                if isinstance(row, dict) and mkey in row:
                    per_strategy.append(row[mkey])
            if per_strategy:
                extra[f"{sentinel}_{strategy}"] = {
                    mkey: sum(per_strategy) / len(per_strategy),
                    "n_variants": len(per_strategy),
                }
                all_scores.extend(per_strategy)
        if all_scores:
            extra[f"{sentinel}_avg"] = {
                mkey: sum(all_scores) / len(all_scores),
                "n_variants": len(all_scores),
            }
    from apps.aunet.eval_visual import summarize_visual
    extra.update(summarize_visual(results))
    return extra
