"""ALIGNED robustness probe — same 5 MC benchmarks x same N items for every axis.

Motivation: the paper's four robustness axes were historically measured on different
benchmark subsets and sample counts (noise: HS+ARC-E @2000; typo: HS @2000; despace:
5 tasks @ full test; PBP-mc: HS/ARC-E/ARC-C @ full test). This module re-measures all
four on the IDENTICAL item sets — TASKS_5 x `limit` items (default 1000) — so the
per-benchmark / per-axis grid is directly comparable.

Axes (variants), all scored by direct loglikelihood over the same (context, choices,
gold) items, both acc (raw total logprob argmax) and acc_norm (byte-length normalized):

  clean                          : baseline (scored once, shared by every axis)
  pbp_space                      : trailing boundary space committed into the prompt
                                   (eval_pbp_mc protocol; identical-bytes across options)
  despace                        : ALL intra-line spaces stripped from the context
                                   (eval_despace_mc "despace" = ctx-only, p=1.0)
  noise_<strategy>_<target>      : BLT 5 strategies x {prompt, completion, both}
                                   (eval_noise fns + per-doc deterministic seeding)
  typo_<op>_<mode>               : 4 QWERTY edit ops x {word, char}, PROMPT-only
                                   (eval_typo fns + seeding; choices stay clean)

Protocol fidelity vs the historical suites:
  - noise/typo corrupt the QUESTION TEXT only, not the "Question: "/"\nAnswer:" scaffold
    (mirrors the field-level process_docs transforms on query/question/goal);
  - despace strips the WHOLE context within lines, scaffold included (mirrors
    eval_despace_mc, which despaces doc_to_text output; the "\nAnswer:" cue survives
    because newlines are preserved);
  - pbp only moves the single boundary space;
  - noise/typo per-doc seeds reproduce the historical corruption exactly on the
    standard-shape tasks (base_seed 1234 = harness.numpy_random_seed of the B200 runs;
    field 0 = prompt, 1+j = j-th choice).
  - winogrande uses the INVERSE item shape (per-option contexts, shared continuation):
    "prompt" targets the contexts (fields 1+j), "completion" the continuation (field 0).

Self-contained on purpose: only needs stdlib + lm_eval (task docs) + a loglikelihood
callable with the lm-eval `.args` request contract, so it runs against any of the
repo's harnesses (apps.aunet.eval / apps.main.eval) at any code vintage.
"""
import json
import logging
import os
import random
import re
import time
from collections import defaultdict
from typing import Callable, Dict, List, Optional, Tuple

logger = logging.getLogger()

TASKS_5 = ["hellaswag", "arc_easy", "arc_challenge", "piqa", "winogrande"]
DEFAULT_LIMIT = 1000

NOISE_SEED = int(os.environ.get("ALIGNED_NOISE_SEED", "1234"))
TYPO_SEED = int(os.environ.get("ALIGNED_TYPO_SEED", "1234"))

# ------------------------------------------------------------------ request shim --
class _Req:
    """Minimal lm-eval request shim: loglikelihood() only reads ``.args``."""
    __slots__ = ("args",)

    def __init__(self, context: str, continuation: str):
        self.args = (context, continuation)


# ------------------------------------------------------------------ item builders --
def _apply_limit(lst: List, limit) -> List:
    if limit is None:
        return lst
    n = max(1, int(limit * len(lst))) if isinstance(limit, float) and 0 < limit <= 1 else min(int(limit), len(lst))
    return lst[:n]


def _items_from_task(task_name: str, limit) -> List[Dict]:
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
        if not isinstance(gold, int):
            try:
                gold = choices.index(gold)
            except ValueError:
                try:
                    gold = int(gold)
                except Exception:
                    continue
        if 0 <= gold < len(choices) and len(choices) >= 2:
            items.append({"context": ctx, "choices": choices, "gold": gold})
    return items


def _winogrande_items(limit) -> List[Dict]:
    """Inverse shape: doc_to_choice gives per-option sentence PREFIXES, doc_to_target the
    SHARED suffix, doc_to_text the gold index. Labelled validation split."""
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
        if isinstance(gold, int) and 0 <= gold < len(contexts) and len(contexts) >= 2 and isinstance(cont, str):
            items.append({"contexts": contexts, "continuation": cont, "gold": gold})
    return items


def _items_for(task: str, limit) -> List[Dict]:
    return _winogrande_items(limit) if task == "winogrande" else _items_from_task(task, limit)


# ------------------------------------------------- deterministic per-doc seeding --
def _seed(base: int, idx: int, strategy_code: int, field: int) -> int:
    """Identical to eval_noise._seed: pure integer mixing, PYTHONHASHSEED-free."""
    h = base & 0x7FFFFFFF
    h = (h * 1000003 + idx) & 0x7FFFFFFFFFFF
    h = (h * 31 + strategy_code) & 0x7FFFFFFFFFFF
    h = (h * 31 + field) & 0x7FFFFFFFFFFF
    return h


# ------------------------------------------------------------- noise (BLT 5x3) --
DROP_RATE = 0.10
REPEAT_RATE = 0.20
REPEAT_MAX = 4
NOISE_STRATEGIES = ["antspeak", "drop", "randomcase", "repeat", "uppercase"]
NOISE_TARGETS = ["prompt", "completion", "both"]
_NOISE_SCODE = {name: i for i, name in enumerate(NOISE_STRATEGIES)}


def _antspeak(text: str, rng: random.Random) -> str:
    return " ".join(list(text.upper()))


def _drop(text: str, rng: random.Random) -> str:
    return "".join(c for c in text if rng.random() >= DROP_RATE)


def _random_case(text: str, rng: random.Random) -> str:
    return "".join(c.upper() if rng.random() < 0.5 else c.lower() for c in text)


def _repeat(text: str, rng: random.Random) -> str:
    out = []
    for c in text:
        if rng.random() < REPEAT_RATE:
            out.append(c * rng.randint(2, REPEAT_MAX))
        else:
            out.append(c)
    return "".join(out)


def _uppercase(text: str, rng: random.Random) -> str:
    return text.upper()


_NOISE_FNS = {
    "antspeak": _antspeak,
    "drop": _drop,
    "randomcase": _random_case,
    "repeat": _repeat,
    "uppercase": _uppercase,
}


# ---------------------------------------------------------------- typo (4x2) --
CHAR_RATE = 0.15
WORD_RATE = 0.30
MIN_WORD_LEN = 4
TYPO_OPS = ["delete", "swap", "key", "insert"]
TYPO_MODES = ["word", "char"]
TYPO_STRATEGIES = [f"{op}_{mode}" for mode in TYPO_MODES for op in TYPO_OPS]
_TYPO_SCODE = {name: i for i, name in enumerate(TYPO_STRATEGIES)}

_QWERTY = {
    "q": "was", "w": "qeasd", "e": "wrsdf", "r": "etdfg", "t": "ryfgh",
    "y": "tughj", "u": "yihjk", "i": "uojkl", "o": "ipkl", "p": "ol",
    "a": "qwsz", "s": "adwezxq", "d": "sferxcw", "f": "dgrtcve", "g": "fhtyvbr",
    "h": "gjyubnt", "j": "hkuinmy", "k": "jliomu", "l": "kopi",
    "z": "asx", "x": "zcsd", "c": "xvdf", "v": "cbfg", "b": "vngh",
    "n": "bmhj", "m": "njk",
}


def _sub_key(c: str, rng: random.Random) -> str:
    neigh = _QWERTY.get(c.lower())
    if not neigh:
        return c
    r = rng.choice(neigh)
    return r.upper() if c.isupper() else r


def _delete_char(text, rng):
    return "".join(c for c in text if not (c.isalpha() and rng.random() < CHAR_RATE))


def _swap_char(text, rng):
    chars = list(text)
    i = 0
    while i < len(chars) - 1:
        if chars[i].isalpha() and chars[i + 1].isalpha() and rng.random() < CHAR_RATE:
            chars[i], chars[i + 1] = chars[i + 1], chars[i]
            i += 2
        else:
            i += 1
    return "".join(chars)


def _key_char(text, rng):
    return "".join(_sub_key(c, rng) if (c.isalpha() and rng.random() < CHAR_RATE) else c for c in text)


def _insert_char(text, rng):
    out = []
    for c in text:
        out.append(c)
        if c.isalpha() and rng.random() < CHAR_RATE:
            out.append(_sub_key(c, rng))
    return "".join(out)


_CHAR_FNS = {"delete": _delete_char, "swap": _swap_char, "key": _key_char, "insert": _insert_char}


def _w_delete(word, rng):
    i = rng.randint(1, len(word) - 2)
    return word[:i] + word[i + 1:]


def _w_swap(word, rng):
    i = rng.randint(1, len(word) - 3)
    w = list(word)
    w[i], w[i + 1] = w[i + 1], w[i]
    return "".join(w)


def _w_key(word, rng):
    i = rng.randint(1, len(word) - 2)
    return word[:i] + _sub_key(word[i], rng) + word[i + 1:]


def _w_insert(word, rng):
    i = rng.randint(1, len(word) - 1)
    return word[:i] + _sub_key(word[i], rng) + word[i:]


_WORD_EDITS = {"delete": _w_delete, "swap": _w_swap, "key": _w_key, "insert": _w_insert}
_WORD_RE = re.compile(r"[A-Za-z]+")


def _word_mode(text, rng, edit):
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


def _typo_fn(strategy: str):
    op, mode = strategy.rsplit("_", 1)
    if mode == "char":
        return _CHAR_FNS[op]
    edit = _WORD_EDITS[op]
    return lambda text, rng: _word_mode(text, rng, edit)


_TYPO_FNS = {s: _typo_fn(s) for s in TYPO_STRATEGIES}


# -------------------------------------------------------------------- despace --
_WS = re.compile(r"[ \t]+")


def _despace(text: str) -> str:
    return "\n".join(_WS.sub("", line) for line in text.split("\n"))


# ------------------------------------------------------------ scaffold handling --
_SCAF_PREFIX = "Question: "
_SCAF_SUFFIX = "\nAnswer:"


def _split_scaffold(ctx: str) -> Tuple[str, str, str]:
    """(prefix, core, suffix): peel the lm-eval MC scaffold so noise/typo only touch the
    question text — mirrors the historical field-level (query/question/goal) transforms.
    HellaSwag has no scaffold -> core is the whole context."""
    pre, core, post = "", ctx, ""
    if core.endswith(_SCAF_SUFFIX):
        core, post = core[: -len(_SCAF_SUFFIX)], _SCAF_SUFFIX
    if core.startswith(_SCAF_PREFIX):
        pre, core = _SCAF_PREFIX, core[len(_SCAF_PREFIX):]
    return pre, core, post


# ------------------------------------------------------------------- variants --
VARIANTS: List[str] = (
    ["clean", "pbp_space", "despace"]
    + [f"noise_{s}_{t}" for s in NOISE_STRATEGIES for t in NOISE_TARGETS]
    + [f"typo_{s}" for s in TYPO_STRATEGIES]
)
CHUNKS: Dict[str, List[str]] = {
    "base": ["clean", "pbp_space", "despace"],
    "noise": [f"noise_{s}_{t}" for s in NOISE_STRATEGIES for t in NOISE_TARGETS],
    "typo": [f"typo_{s}" for s in TYPO_STRATEGIES],
}


def _perturb_parts(variant: str, idx: int, ctx_core: str, choices: List[str],
                   inverse: bool) -> Tuple[str, List[str]]:
    """Return (perturbed core-or-cores marker handled by caller). For standard shape,
    `ctx_core` is the scaffold-free question text and `choices` the stripped options.
    For winogrande (inverse=True), `choices` are the per-option CONTEXTS and `ctx_core`
    the shared continuation (field roles swap: prompt<->per-option strings)."""
    if variant.startswith("noise_"):
        _, strategy, target = variant.split("_", 2)
        fn, scode, base = _NOISE_FNS[strategy], _NOISE_SCODE[strategy], NOISE_SEED
        if inverse:
            do_ctxs = target in ("prompt", "both")       # contexts are the prompt side
            do_cont = target in ("completion", "both")
        else:
            do_ctxs = target in ("completion", "both")    # `choices` are completions
            do_cont = target in ("prompt", "both")        # `ctx_core` is the prompt
        core = fn(ctx_core, random.Random(_seed(base, idx, scode, 0))) if do_cont else ctx_core
        outs = [fn(c, random.Random(_seed(base, idx, scode, 1 + j))) if do_ctxs else c
                for j, c in enumerate(choices)]
        return core, outs
    if variant.startswith("typo_"):
        strategy = variant[len("typo_"):]
        fn, scode, base = _TYPO_FNS[strategy], _TYPO_SCODE[strategy], TYPO_SEED
        if inverse:  # prompt side = per-option contexts
            outs = [fn(c, random.Random(_seed(base, idx, scode, 1 + j))) for j, c in enumerate(choices)]
            return ctx_core, outs
        core = fn(ctx_core, random.Random(_seed(base, idx, scode, 0)))
        return core, choices
    raise ValueError(variant)


def _build(item: Dict, variant: str, idx: int) -> List[Tuple[str, str]]:
    """[(context, continuation)] per option for one variant of one item."""
    if "contexts" in item:  # winogrande inverse shape
        cont = item["continuation"]
        cont = cont[1:] if cont.startswith(" ") else cont
        ctxs = [c.rstrip(" ") for c in item["contexts"]]
        if variant == "clean":
            return [(c, " " + cont) for c in ctxs]
        if variant == "pbp_space":
            return [(c + " ", cont) for c in ctxs]
        if variant == "despace":
            return [(_despace(c), " " + cont) for c in ctxs]
        p_cont, p_ctxs = _perturb_parts(variant, idx, cont, ctxs, inverse=True)
        return [(c.rstrip(" "), " " + p_cont) for c in p_ctxs]

    base = (item["context"]).rstrip(" ")
    opts = [o[1:] if o.startswith(" ") else o for o in item["choices"]]
    if variant == "clean":
        return [(base, " " + o) for o in opts]
    if variant == "pbp_space":
        return [(base + " ", o) for o in opts]
    if variant == "despace":
        ctx = _despace(base)
        return [(ctx, " " + o) for o in opts]
    pre, core, post = _split_scaffold(base)
    p_core, p_opts = _perturb_parts(variant, idx, core, opts, inverse=False)
    ctx = pre + p_core + post
    return [(ctx, " " + o) for o in p_opts]


# -------------------------------------------------------------------- scoring --
def _score_chunk(loglikelihood, items: List[Dict], variants: List[str]):
    """Score `variants` over `items` in ONE loglikelihood call.
    Returns {variant: {"acc","acc_norm","n","bits":{"acc":[...],"acc_norm":[...]}}}."""
    reqs: List[_Req] = []
    layout: List[Tuple[int, str, int]] = []
    clens: List[int] = []
    for ii, item in enumerate(items):
        for v in variants:
            pairs = _build(item, v, ii)
            layout.append((ii, v, len(pairs)))
            for c, k in pairs:
                reqs.append(_Req(c, k))
                clens.append(max(1, len(k.encode("utf-8"))))
    out = loglikelihood(reqs)
    pos = 0
    bits = {v: {"acc": [0] * len(items), "acc_norm": [0] * len(items)} for v in variants}
    for (ii, v, n) in layout:
        gold = items[ii]["gold"]
        lls = [out[pos + j][0] for j in range(n)]
        lns = [clens[pos + j] for j in range(n)]
        pos += n
        pred = max(range(n), key=lambda j: lls[j])
        pred_norm = max(range(n), key=lambda j: lls[j] / lns[j])
        bits[v]["acc"][ii] = int(pred == gold)
        bits[v]["acc_norm"][ii] = int(pred_norm == gold)
    res = {}
    for v in variants:
        n = len(items)
        res[v] = {"acc": sum(bits[v]["acc"]) / max(n, 1),
                  "acc_norm": sum(bits[v]["acc_norm"]) / max(n, 1),
                  "n": n, "bits": bits[v]}
    return res


def _add_deltas(task_res: Dict[str, dict]):
    b = task_res.get("clean")
    if not b:
        return
    for v, r in task_res.items():
        if v != "clean" and "acc" in r:
            r["delta_acc"] = r["acc"] - b["acc"]
            r["delta_acc_norm"] = r["acc_norm"] - b["acc_norm"]


def _axis_rollups(task_res: Dict[str, dict]):
    """Per-task axis aggregates: noise_avg over 15 variants, typo_avg over 8."""
    for axis, vs in (("noise", CHUNKS["noise"]), ("typo", CHUNKS["typo"])):
        got = [task_res[v] for v in vs if v in task_res and "acc" in task_res[v]]
        if not got:
            continue
        k = len(got)
        agg = {m: sum(r[m] for r in got) / k for m in ("acc", "acc_norm")}
        for m in ("delta_acc", "delta_acc_norm"):
            if all(m in r for r in got):
                agg[m] = sum(r[m] for r in got) / k
        agg["n"] = got[0]["n"]
        agg["n_variants"] = k
        task_res[f"{axis}_avg"] = agg


def run_robust_aligned(loglikelihood: Callable[[List[_Req]], List[Tuple[float, bool]]],
                       limit: int = DEFAULT_LIMIT,
                       tasks: Optional[List[str]] = None,
                       out_path: Optional[str] = None,
                       chunks: Optional[List[str]] = None) -> Dict:
    """Run the aligned grid. Dumps to `out_path` incrementally after every
    (task, chunk); a re-run with the same out_path resumes (skips completed chunks)."""
    tasks = tasks or TASKS_5
    chunk_names = chunks or list(CHUNKS.keys())
    results: Dict = {"meta": {"limit": limit, "tasks": tasks,
                              "noise_seed": NOISE_SEED, "typo_seed": TYPO_SEED},
                     "per_task": {}}
    if out_path and os.path.exists(out_path):
        try:
            with open(out_path) as f:
                prev = json.load(f)
            if prev.get("meta", {}).get("limit") == limit:
                results = prev
                logger.info(f"robust_aligned: resuming from {out_path}")
        except Exception as e:
            logger.warning(f"robust_aligned: could not resume from {out_path}: {e}")

    def dump():
        if out_path:
            tmp = out_path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(results, f)
            os.replace(tmp, out_path)

    for task in tasks:
        task_res = results["per_task"].setdefault(task, {})
        pending = [cn for cn in chunk_names
                   if not all(v in task_res for v in CHUNKS[cn])]
        if not pending:
            logger.info(f"robust_aligned[{task}]: all chunks present, skipping")
            continue
        items = _items_for(task, limit)
        logger.info(f"robust_aligned[{task}]: {len(items)} items, chunks={pending}")
        for cn in pending:
            t0 = time.time()
            got = _score_chunk(loglikelihood, items, CHUNKS[cn])
            task_res.update(got)
            _add_deltas(task_res)
            _axis_rollups(task_res)
            dump()
            logger.info(f"robust_aligned[{task}/{cn}]: done in {time.time() - t0:.0f}s "
                        + str({v: round(task_res[v]['acc_norm'], 4) for v in CHUNKS[cn][:3]}))

    # macro (equal-weight) averages across tasks, per variant + per axis rollup
    macro = {}
    keys = VARIANTS + ["noise_avg", "typo_avg"]
    for v in keys:
        got = [results["per_task"][t][v] for t in tasks
               if v in results["per_task"].get(t, {}) and "acc" in results["per_task"][t][v]]
        if len(got) == len(tasks):
            agg = {m: sum(r[m] for r in got) / len(got) for m in ("acc", "acc_norm")}
            for m in ("delta_acc", "delta_acc_norm"):
                if all(m in r for r in got):
                    agg[m] = sum(r[m] for r in got) / len(got)
            agg["n_strata"] = len(got)
            macro[v] = agg
    results["macro_avg"] = macro
    dump()
    return results
