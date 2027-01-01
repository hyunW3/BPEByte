"""Prompt Boundary Problem (PBP) eval — Experiment A (cut-point BPC invariance).

Ref: Vieira et al., "Sampling from Your Language Model One Byte at a Time"
(arXiv:2506.14123). See repo-root `Prompt_boundary_problem_example.md` for the design.

Idea
----
A faithful LM should score the same underlying string the same way regardless of WHERE
the prompt/continuation cut falls. For a BPE/token-level model a cut that lands mid-token
(canonically: a trailing space, or any boundary char that is part of a multi-byte token)
forces an off-distribution tokenization of the prompt -> the conditional distribution of the
next bytes is distorted. Byte-level models (AU-Net 2, BPEByte) consume raw bytes and are
cut-invariant by construction, so they pay no penalty.

We measure the WORD-region cost under two cuts of the *same* string, decomposed so both
variants score the SAME bytes (so the comparison is normalization-free):

    item = (prefix, boundary, word)          # natural text = prefix + boundary + word
    aligned   : P(word | prefix , boundary-NOT-committed)
              = P(boundary+word | prefix) - P(boundary | prefix)        # telescopes
    misaligned: P(word | prefix + boundary)  # boundary committed into the prompt (mid-token)

    BPC = -logP(word) / (len(word_bytes) * ln 2)
    delta_bpc = BPC(misaligned) - BPC(aligned)

For a byte model the two conditionals are byte-identical -> delta_bpc == 0 (exactly).
For a BPE model the committed boundary re-tokenizes the prefix tail -> delta_bpc > 0.

Strata (Experiment A = English; Experiment C = code + Chinese, same machinery):
    en_space    trailing-space PBP (the classic "don't end your prompt with a space")
    code_space  same effect in code context (" range" vs "range")
    zh_char     no whitespace; boundary is a real char inside a multi-char token (北|京)

Integration: put the sentinel ``pbp`` in harness.tasks. launch_eval pops it, runs
``run_pbp`` directly through the model wrapper's ``loglikelihood`` (no lm-eval task needed),
and merges the aggregate rows into results. Works unchanged for apps/aunet (byte) and
apps/main (Llama) because both expose an identical ``EvalHarnessLM.loglikelihood``.
"""
import json
import logging
import math
from collections import defaultdict
from typing import Callable, Dict, List, Optional, Tuple

logger = logging.getLogger()

PBP_SENTINEL = "pbp"
_LN2 = math.log(2.0)


class _Req:
    """Minimal lm-eval request shim: loglikelihood() only reads ``.args``."""

    __slots__ = ("args",)

    def __init__(self, context: str, continuation: str):
        self.args = (context, continuation)


# Curated items: natural text == prefix + boundary + word. `boundary` is the single
# unit that is either committed into the prompt (misaligned) or scored with the word
# (aligned). For en/code it is a space; for zh it is a character inside a BPE token.
PBP_ITEMS: List[Dict[str, str]] = [
    # --- en_space: trailing-space PBP ---------------------------------------------
    {"stratum": "en_space", "prefix": "I went to the store and bought some", "boundary": " ", "word": "milk"},
    {"stratum": "en_space", "prefix": "She opened the window to let in some fresh", "boundary": " ", "word": "air"},
    {"stratum": "en_space", "prefix": "The capital of France is", "boundary": " ", "word": "Paris"},
    {"stratum": "en_space", "prefix": "He could not believe how", "boundary": " ", "word": "expensive"},
    {"stratum": "en_space", "prefix": "They walked along the sandy", "boundary": " ", "word": "beach"},
    {"stratum": "en_space", "prefix": "The scientists published their", "boundary": " ", "word": "findings"},
    {"stratum": "en_space", "prefix": "After the storm the sky turned a brilliant", "boundary": " ", "word": "orange"},
    {"stratum": "en_space", "prefix": "My favorite kind of music is", "boundary": " ", "word": "jazz"},
    {"stratum": "en_space", "prefix": "The recipe calls for two cups of", "boundary": " ", "word": "flour"},
    {"stratum": "en_space", "prefix": "We will arrive at the airport in the", "boundary": " ", "word": "morning"},
    {"stratum": "en_space", "prefix": "The old library smelled of dust and", "boundary": " ", "word": "leather"},
    {"stratum": "en_space", "prefix": "Photosynthesis converts sunlight into", "boundary": " ", "word": "energy"},
    # --- code_space: PBP in code ("▁range" vs "range") -------------------------
    {"stratum": "code_space", "prefix": "for i in", "boundary": " ", "word": "range(10):"},
    {"stratum": "code_space", "prefix": "import numpy as", "boundary": " ", "word": "np"},
    {"stratum": "code_space", "prefix": "def add(a, b):\n    return a +", "boundary": " ", "word": "b"},
    {"stratum": "code_space", "prefix": "x = [i * 2 for i in", "boundary": " ", "word": "range(n)]"},
    {"stratum": "code_space", "prefix": "if value is not", "boundary": " ", "word": "None:"},
    {"stratum": "code_space", "prefix": "print('hello,', name +", "boundary": " ", "word": "'!')"},
    {"stratum": "code_space", "prefix": "result = sorted(items, key=lambda", "boundary": " ", "word": "x: x.score)"},
    {"stratum": "code_space", "prefix": "while not", "boundary": " ", "word": "done:"},
    # --- zh_char: no whitespace; boundary char lives inside a multi-char token ------
    {"stratum": "zh_char", "prefix": "中国的首都是北", "boundary": "", "word": "京"},  # mid 北京 (split before word)
    {"stratum": "zh_char", "prefix": "中国的首都是", "boundary": "北", "word": "京"},   # 北 committed -> split 北|京
    {"stratum": "zh_char", "prefix": "我喜欢吃苹", "boundary": "", "word": "果"},
    {"stratum": "zh_char", "prefix": "我喜欢吃", "boundary": "苹", "word": "果"},
    {"stratum": "zh_char", "prefix": "今天天气很", "boundary": "", "word": "好"},
    {"stratum": "zh_char", "prefix": "他正在学习计算", "boundary": "", "word": "机"},
    {"stratum": "zh_char", "prefix": "他正在学习计", "boundary": "算", "word": "机"},
    {"stratum": "zh_char", "prefix": "这本书非常有", "boundary": "", "word": "趣"},
]


_DEFAULT_CORPUS = "/path/to/workspace/AUNet/runs/pbp_items.jsonl"


def load_items(path: Optional[str] = None) -> List[Dict[str, str]]:
    """Corpus-scale items if available, else curated PBP_ITEMS. Resolution order:
    explicit `path` -> $PBP_ITEMS_PATH -> the default corpus file (pbp_gen output) -> curated."""
    import os as _os
    if not path:
        path = _os.environ.get("PBP_ITEMS_PATH") or (_DEFAULT_CORPUS if _os.path.exists(_DEFAULT_CORPUS) else None)
    if not path:
        return list(PBP_ITEMS)
    items = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def pop_pbp_sentinel(tasks) -> Tuple[list, bool]:
    """Split the ``pbp`` sentinel out of harness.tasks. Returns (remaining_tasks, run_pbp)."""
    if not tasks:
        return tasks, False
    remaining = [t for t in tasks if t != PBP_SENTINEL]
    return remaining, len(remaining) != len(tasks)


def cap_per_stratum(items: List[Dict[str, str]], limit) -> List[Dict[str, str]]:
    """Cap items to `limit` PER stratum (so every stratum stays represented), honoring lm-eval's
    `limit` semantics: int -> first N per stratum; float in (0,1] -> that fraction per stratum;
    None -> unchanged (full cached corpus)."""
    if limit is None:
        return items
    from collections import OrderedDict
    groups: "OrderedDict[str, List[Dict[str, str]]]" = OrderedDict()
    for it in items:
        groups.setdefault(it.get("stratum", "_"), []).append(it)
    out: List[Dict[str, str]] = []
    for g in groups.values():
        n = max(1, int(limit * len(g))) if isinstance(limit, float) and 0 < limit <= 1 else min(int(limit), len(g))
        out.extend(g[:n])
    return out


def run_pbp(loglikelihood: Callable[[List[_Req]], List[Tuple[float, bool]]],
            items: Optional[List[Dict[str, str]]] = None,
            limit=None) -> Dict[str, dict]:
    """Score every item's aligned/misaligned word-region BPC and aggregate per stratum.

    ``loglikelihood`` is ``EvalHarnessLM.loglikelihood`` (or any callable with the same
    contract: list of requests with ``.args == (context, continuation)`` -> list of
    ``(summed_logprob_nats, is_greedy)`` over the continuation).

    ``limit`` (from harness.limit) takes PRIORITY over the pre-cached corpus: when set, the loaded
    items are capped per stratum so a quick `limit=5` debug run scores ~5 items/stratum, not the
    full cached corpus.
    """
    items = items if items is not None else load_items()
    items = cap_per_stratum(items, limit)

    # Normalize the boundary/word split: when the boundary commits a trailing space into the prompt
    # AND the next word ALSO carries a leading space, drop the word's duplicate leading space. Else
    # the committed prompt would end in "  " and word_bytes would count a phantom leading-space byte,
    # corrupting the BPC. (After this, boundary+word and prefix+boundary -> word have exactly one space.)
    def _dedupe_boundary_space(it):
        b, w = it.get("boundary", ""), it["word"]
        if b.endswith(" ") and w.startswith(" "):
            return {**it, "word": w[1:]}
        return it
    items = [_dedupe_boundary_space(it) for it in items]

    # Build 3 requests per item (full_aligned, boundary, misaligned) in one flat batch.
    reqs: List[_Req] = []
    for it in items:
        prefix, boundary, word = it["prefix"], it.get("boundary", ""), it["word"]
        reqs.append(_Req(prefix, boundary + word))   # P(boundary+word | prefix)
        reqs.append(_Req(prefix, boundary))          # P(boundary | prefix)
        reqs.append(_Req(prefix + boundary, word))   # P(word | prefix+boundary)

    out = loglikelihood(reqs)

    per_stratum: Dict[str, List[Tuple[float, float, float]]] = defaultdict(list)
    samples: List[dict] = []
    for i, it in enumerate(items):
        ll_full, _ = out[3 * i]
        ll_bound, _ = out[3 * i + 1]
        ll_mis, _ = out[3 * i + 2]
        word_bytes = len(it["word"].encode("utf-8"))
        if word_bytes == 0:
            continue
        word_ll_aligned = ll_full - ll_bound          # telescopes to P(word | prefix+boundary) for byte LMs
        word_ll_misaligned = ll_mis
        bpc_aligned = -word_ll_aligned / (word_bytes * _LN2)
        bpc_misaligned = -word_ll_misaligned / (word_bytes * _LN2)
        delta = bpc_misaligned - bpc_aligned
        per_stratum[it["stratum"]].append((bpc_aligned, bpc_misaligned, delta))
        samples.append({
            "stratum": it["stratum"], "prefix": it["prefix"],
            "boundary": it.get("boundary", ""), "word": it["word"],
            "bpc_aligned": bpc_aligned, "bpc_misaligned": bpc_misaligned, "delta_bpc": delta,
        })

    results: Dict[str, dict] = {}
    per_stratum_agg: List[dict] = []
    total_n = 0
    for stratum, rows in per_stratum.items():
        agg = _agg(rows)
        results[f"pbp_{stratum}"] = agg
        per_stratum_agg.append(agg)
        total_n += agg["n"]
    if per_stratum_agg:
        # Overall = EQUAL-weight (macro) average across strata: every stratum contributes 1/K
        # regardless of its item count, so a larger stratum cannot dominate the headline number.
        # (With a balanced corpus this equals the pooled per-item mean; with an imbalanced corpus
        # it does not.) `n` is kept as the total item count for reference.
        k = len(per_stratum_agg)
        results["pbp_overall"] = {
            "bpc_aligned": sum(a["bpc_aligned"] for a in per_stratum_agg) / k,
            "bpc_misaligned": sum(a["bpc_misaligned"] for a in per_stratum_agg) / k,
            "delta_bpc": sum(a["delta_bpc"] for a in per_stratum_agg) / k,
            "n": total_n,
            "n_strata": k,
        }
        results["pbp_overall"]["samples"] = samples
    summary = {k: {kk: round(vv, 4) for kk, vv in v.items() if kk != "samples" and isinstance(vv, float)}
               for k, v in results.items()}
    logger.info(f"PBP results: {summary}")
    return results


def _agg(rows: List[Tuple[float, float, float]]) -> dict:
    n = len(rows)
    a = sum(r[0] for r in rows) / n
    m = sum(r[1] for r in rows) / n
    d = sum(r[2] for r in rows) / n
    return {"bpc_aligned": a, "bpc_misaligned": m, "delta_bpc": d, "n": n}
