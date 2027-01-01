# Copyright (c) Meta Platforms, Inc. and affiliates.
"""Noisy-QUESTION HellaSwag — realistic-typo robustness probe (CUTE-flavoured).

A third member of the BLT Table-3 robustness family, complementing the noised-
HellaSwag suite (``eval_noise.py`` / ``eval_noise_gen.py``). Where that suite uses
the five *aggressive, unnatural* BLT strategies (antspeak/drop/randomcase/repeat/
uppercase), this module corrupts the HellaSwag **question (stem) only** with
*realistic typos* — misspellings and missing characters of the kind a human
actually produces — and leaves the answer endings CLEAN. It is the input-corruption
analogue of CUTE: CUTE asks "can you manipulate characters", this asks "are you
robust when the input characters are corrupted". For a byte/char model a typo
changes a few bytes; for a BPE model it shatters the token sequence — so the
clean-vs-noisy acc_norm gap is the byte-robustness signal.

Four single-character edit OPERATIONS (each its own subtask, CUTE-style), grounded
in Belinkov & Bisk 2018 ("Synthetic and Natural Noise Both Break NMT"):
  - delete : drop a character          (the "missing character")
  - swap   : transpose two adjacent characters (the most common real typo)
  - key    : substitute a QWERTY-adjacent key  (fat-finger misspelling)
  - insert : insert a QWERTY-adjacent key

Each operation is applied under two SEVERITY MODES:
  - word : per-word, ONE edit on an INTERIOR character (first & last preserved —
           the "Cmabrigde" effect), on a random ``WORD_RATE`` fraction of eligible
           words (alphabetic, length >= MIN_WORD_LEN). The natural, misspelling-like
           model.
  - char : per-character, each alphabetic character independently corrupted with
           probability ``CHAR_RATE``, anywhere (no first/last protection). The
           harsher BLT-style model.

=> 4 ops x 2 modes = 8 prompt-only task variants. Scoring is the IDENTICAL
multiple_choice loglikelihood -> acc_norm path as clean ``hellaswag`` (the noise is
a pure task-side transform on ``query``), so it composes with the byte tokenizer
unchanged. Deterministic per-doc seeding is reused from ``eval_noise._seed`` so the
corruption is byte-identical across checkpoints/processes/hosts.

Kept on a SEPARATE sentinel/aggregate (``hellaswag_typo`` -> ``hellaswag_typo_avg``)
so it does NOT alter the BLT-exact ``hellaswag_noise_avg``.

Usage in a config — put the sentinel in ``harness.tasks`` (add clean ``hellaswag``
for the baseline gap):

    eval:
      harness:
        tasks: [hellaswag, hellaswag_typo]   # -> 1 + 8 = 9 task rows + aggregates
"""

import copy
import random
import re
from typing import Callable, Dict, List

# Reuse the hash-randomization-free deterministic seeding from the noise suite.
from apps.aunet.eval_noise import _seed

# Sentinel a config places in harness.tasks to request the suite.
NOISE_SENTINEL = "hellaswag_typo"
# Stock lm-eval task the variants are cloned from.
NOISE_BASE_TASK = "hellaswag"

# Order is fixed so the aggregate average and the per-strategy seeds are reproducible.
OPS = ["delete", "swap", "key", "insert"]
MODES = ["word", "char"]
# strategy name = "<op>_<mode>"; ordered mode-major so appending never renumbers.
STRATEGIES = [f"{op}_{mode}" for mode in MODES for op in OPS]
_STRATEGY_CODE = {name: i for i, name in enumerate(STRATEGIES)}

# Tunable severities.
CHAR_RATE = 0.15     # per-character corruption probability (char mode)
WORD_RATE = 0.30     # fraction of eligible words corrupted (word mode)
MIN_WORD_LEN = 4     # only words this long are eligible in word mode

# QWERTY physical-adjacency map (lowercase) for the "key" / "insert" fat-finger ops.
_QWERTY: Dict[str, str] = {
    "q": "was", "w": "qeasd", "e": "wrsdf", "r": "etdfg", "t": "ryfgh",
    "y": "tughj", "u": "yihjk", "i": "uojkl", "o": "ipkl", "p": "ol",
    "a": "qwsz", "s": "adwezxq", "d": "sferxcw", "f": "dgrtcve", "g": "fhtyvbr",
    "h": "gjyubnt", "j": "hkuinmy", "k": "jliomu", "l": "kopi",
    "z": "asx", "x": "zcsd", "c": "xvdf", "v": "cbfg", "b": "vngh",
    "n": "bmhj", "m": "njk",
}


# --------------------------------------------------------------------------- #
# Character-level edit primitives                                              #
# --------------------------------------------------------------------------- #
def _sub_key(c: str, rng: random.Random) -> str:
    """Replace ``c`` with a random QWERTY-adjacent key, preserving case."""
    neigh = _QWERTY.get(c.lower())
    if not neigh:
        return c
    r = rng.choice(neigh)
    return r.upper() if c.isupper() else r


# --------------------------------------------------------------------------- #
# Per-character (harsh) mode: corrupt each alpha char independently w.p. CHAR_RATE
# --------------------------------------------------------------------------- #
def _delete_char(text: str, rng: random.Random) -> str:
    return "".join(c for c in text if not (c.isalpha() and rng.random() < CHAR_RATE))


def _swap_char(text: str, rng: random.Random) -> str:
    chars = list(text)
    i = 0
    while i < len(chars) - 1:
        if chars[i].isalpha() and chars[i + 1].isalpha() and rng.random() < CHAR_RATE:
            chars[i], chars[i + 1] = chars[i + 1], chars[i]
            i += 2  # skip ahead so the swapped pair is not immediately swapped back
        else:
            i += 1
    return "".join(chars)


def _key_char(text: str, rng: random.Random) -> str:
    return "".join(
        _sub_key(c, rng) if (c.isalpha() and rng.random() < CHAR_RATE) else c
        for c in text
    )


def _insert_char(text: str, rng: random.Random) -> str:
    out = []
    for c in text:
        out.append(c)
        if c.isalpha() and rng.random() < CHAR_RATE:
            out.append(_sub_key(c, rng))  # insert an adjacent key after c
    return "".join(out)


_CHAR_FNS: Dict[str, Callable[[str, random.Random], str]] = {
    "delete": _delete_char,
    "swap": _swap_char,
    "key": _key_char,
    "insert": _insert_char,
}


# --------------------------------------------------------------------------- #
# Per-word (realistic) mode: one INTERIOR edit, first/last preserved           #
# --------------------------------------------------------------------------- #
def _w_delete(word: str, rng: random.Random) -> str:
    i = rng.randint(1, len(word) - 2)           # interior index
    return word[:i] + word[i + 1:]


def _w_swap(word: str, rng: random.Random) -> str:
    i = rng.randint(1, len(word) - 3)           # swap (i, i+1), both interior
    w = list(word)
    w[i], w[i + 1] = w[i + 1], w[i]
    return "".join(w)


def _w_key(word: str, rng: random.Random) -> str:
    i = rng.randint(1, len(word) - 2)
    return word[:i] + _sub_key(word[i], rng) + word[i + 1:]


def _w_insert(word: str, rng: random.Random) -> str:
    i = rng.randint(1, len(word) - 1)           # insert before an interior char
    return word[:i] + _sub_key(word[i], rng) + word[i:]


_WORD_EDITS: Dict[str, Callable[[str, random.Random], str]] = {
    "delete": _w_delete,
    "swap": _w_swap,
    "key": _w_key,
    "insert": _w_insert,
}

_WORD_RE = re.compile(r"[A-Za-z]+")


def _word_mode(text: str, rng: random.Random, edit: Callable) -> str:
    """Corrupt a WORD_RATE fraction of eligible (alpha, len>=MIN_WORD_LEN) words,
    one interior edit each. Edits are applied left-to-right over the chosen spans."""
    elig = [m.span() for m in _WORD_RE.finditer(text) if m.end() - m.start() >= MIN_WORD_LEN]
    if not elig:
        return text
    n = round(len(elig) * WORD_RATE)
    if n <= 0:
        return text
    chosen = sorted(rng.sample(range(len(elig)), n))
    out, prev = [], 0
    for k in chosen:
        s, e = elig[k]
        out.append(text[prev:s])
        out.append(edit(text[s:e], rng))
        prev = e
    out.append(text[prev:])
    return "".join(out)


# --------------------------------------------------------------------------- #
# Strategy dispatch                                                            #
# --------------------------------------------------------------------------- #
def _make_noise_fn(op: str, mode: str) -> Callable[[str, random.Random], str]:
    if mode == "char":
        return _CHAR_FNS[op]
    edit = _WORD_EDITS[op]
    return lambda text, rng: _word_mode(text, rng, edit)


_NOISE_FNS: Dict[str, Callable[[str, random.Random], str]] = {
    f"{op}_{mode}": _make_noise_fn(op, mode) for mode in MODES for op in OPS
}


# --------------------------------------------------------------------------- #
# process_docs builder: noise the QUESTION (query) only                        #
# --------------------------------------------------------------------------- #
def _make_process_docs(base_process_docs, strategy: str, base_seed: int):
    """Run stock HellaSwag preprocessing, then typo-corrupt ``query`` (the stem)
    only — the choices/endings are left clean (question-noise probe)."""
    noise_fn = _NOISE_FNS[strategy]
    scode = _STRATEGY_CODE[strategy]

    def process_docs(dataset):
        if base_process_docs is not None:
            dataset = base_process_docs(dataset)

        def _noise(doc, idx):
            rng = random.Random(_seed(base_seed, idx, scode, 0))  # field 0 = prompt
            return {"query": noise_fn(doc["query"], rng)}

        return dataset.map(_noise, with_indices=True)

    return process_docs


# --------------------------------------------------------------------------- #
# Public API                                                                   #
# --------------------------------------------------------------------------- #
def variant_name(strategy: str) -> str:
    return f"{NOISE_SENTINEL}_{strategy}"


def build_typo_tasks(base_seed: int = 0) -> List:
    """Build the 8 typo-question HellaSwag ConfigurableTask objects, cloned from the
    stock ``hellaswag`` task (so loglikelihood -> acc_norm scoring is unchanged)."""
    from lm_eval.tasks import TaskManager
    from lm_eval.api.task import ConfigurableTask

    base_task = TaskManager().load(NOISE_BASE_TASK)["tasks"][NOISE_BASE_TASK]
    base_config = base_task.config
    base_dict = base_config.to_dict()
    base_process_docs = base_config.process_docs  # the real callable

    tasks = []
    for strategy in STRATEGIES:
        cfg = copy.deepcopy(base_dict)
        cfg["task"] = variant_name(strategy)
        # deepcopy turns the callable into its source string; restore the real
        # callable wrapped with the typo transform.
        cfg["process_docs"] = _make_process_docs(base_process_docs, strategy, base_seed)
        tasks.append(ConfigurableTask(config=cfg))
    return tasks


def expand_typo_tasks(tasks, base_seed: int = 0):
    """Replace the ``hellaswag_typo`` sentinel in a task list with the 8 typo
    ConfigurableTask objects. No-op if the sentinel is absent."""
    if not tasks or NOISE_SENTINEL not in tasks:
        return tasks
    expanded = []
    for t in tasks:
        if t == NOISE_SENTINEL:
            expanded.extend(build_typo_tasks(base_seed))
        else:
            expanded.append(t)
    return expanded


_METRIC_KEY = "acc_norm,none"


def summarize_typo(results: dict) -> dict:
    """BLT-style aggregates over the 8 typo variants (mean acc_norm):
      - ``hellaswag_typo_avg``         : over all present variants
      - ``hellaswag_typo_<op>``        : over that op's 2 modes (word/char)
      - ``hellaswag_typo_<mode>``      : over that mode's 4 ops
    Missing variants are skipped; each aggregate records ``n_variants``."""
    extra = {}
    all_scores = []

    def _mean_row(scores):
        return {_METRIC_KEY: sum(scores) / len(scores), "n_variants": len(scores)}

    for op in OPS:
        scores = [results[variant_name(f"{op}_{m}")][_METRIC_KEY]
                  for m in MODES
                  if isinstance(results.get(variant_name(f"{op}_{m}")), dict)
                  and _METRIC_KEY in results[variant_name(f"{op}_{m}")]]
        if scores:
            extra[f"{NOISE_SENTINEL}_{op}"] = _mean_row(scores)
    for mode in MODES:
        scores = [results[variant_name(f"{op}_{mode}")][_METRIC_KEY]
                  for op in OPS
                  if isinstance(results.get(variant_name(f"{op}_{mode}")), dict)
                  and _METRIC_KEY in results[variant_name(f"{op}_{mode}")]]
        if scores:
            extra[f"{NOISE_SENTINEL}_{mode}"] = _mean_row(scores)
            all_scores.extend(scores)
    if all_scores:
        extra[f"{NOISE_SENTINEL}_avg"] = _mean_row(all_scores)
    return extra
