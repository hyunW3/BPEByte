"""BrittleBench-style prompt-sensitivity eval (arXiv:2603.13285, Romanou et al. 2026).

The paper's benchmark is NOT released ("Code will be released soon"), so this module
REPRODUCES its taxonomy of semantics-preserving prompt perturbations on our MCQ setup —
the 11 mechanical types out of its ~15 (the 3 LLM-paraphrasing variants and explanatory
augmentation are skipped: they need a paraphraser model and are the ones the paper itself
flags as confounded by "LLM text is easier for LLMs").

Categories (paper Sec. 2): word manipulation {typos, word split, word merge, punctuation
spaces, space runs, stop-word drop}; prompt padding {spaces, quotes, newlines}; prompt
augmentation {persona, EmotionPrompt}. All perturb the QUESTION block only: the final
"Answer:" cue line and the choice continuations stay byte-identical, so delta_acc is
attributable to the perturbation (and the option scoring stays comparable across variants).

Tasks: QA-format MCQ only (ARC-E/ARC-C/PIQA — the cloze-style HS/WinoGrande are excluded
because padding/augmentation text would sit mid-sentence, which is no longer
semantics-preserving). Scored via the shared _Req loglikelihood contract (see eval_pbp_mc).

Integration: sentinel "brittle_mc" in harness.tasks, popped in launch_eval and scored via
wrap.loglikelihood (mirrors the "despace_mc" sentinel).
"""
import logging
import os
import random
import re
from collections import defaultdict
from typing import Callable, Dict, List, Tuple

from apps.aunet.eval_pbp import _Req
from apps.aunet.eval_pbp_mc import _items_from_task, _apply_limit  # noqa: F401 (limit reused via items)

logger = logging.getLogger()

BRITTLE_MC_SENTINEL = "brittle_mc"

BRITTLE_TASKS = os.environ.get("BRITTLE_TASKS", "arc_easy,arc_challenge,piqa").split(",")
BASE_SEED = int(os.environ.get("BRITTLE_SEED", "1234"))
RATE = float(os.environ.get("BRITTLE_RATE", "0.15"))   # per-word / per-space application prob

_STOP = set("the a an of to in on at by for with is are was were be been that this it its as".split())
_PUNCT = re.compile(r"([,.;:?!])")
PERSONA = "You are an expert who answers questions accurately.\n\n"
EMOTION = " This is very important to my career."


def _typos(t, rng):      # swap two adjacent inner characters of a word
    def f(w):
        if len(w) >= 4 and rng.random() < RATE:
            i = rng.randrange(1, len(w) - 2)
            return w[:i] + w[i + 1] + w[i] + w[i + 2:]
        return w
    return " ".join(f(w) for w in t.split(" "))


def _word_split(t, rng):
    def f(w):
        if len(w) >= 4 and rng.random() < RATE:
            i = rng.randrange(2, len(w) - 1)
            return w[:i] + " " + w[i:]
        return w
    return " ".join(f(w) for w in t.split(" "))


def _word_merge(t, rng):
    out = []
    for ch in t:
        if ch == " " and rng.random() < RATE:
            continue
        out.append(ch)
    return "".join(out)


def _punct_space(t, rng):
    return _PUNCT.sub(r" \1", t)


def _space_run(t, rng):
    return "".join(" " * rng.randint(2, 4) if (ch == " " and rng.random() < RATE) else ch
                   for ch in t)


def _drop_stop(t, rng):
    return " ".join(w for w in t.split(" ") if w.lower().strip(",.?!;:") not in _STOP)


# variant -> (question-block transform, leading pad, trailing pad)
VARIANT_FNS: Dict[str, Tuple] = {
    "clean":       (None, "", ""),
    "typos":       (_typos, "", ""),
    "word_split":  (_word_split, "", ""),
    "word_merge":  (_word_merge, "", ""),
    "punct_space": (_punct_space, "", ""),
    "space_run":   (_space_run, "", ""),
    "drop_stop":   (_drop_stop, "", ""),
    "pad_space":   (None, "    ", "    "),
    "pad_quote":   (None, '"', '"'),
    "pad_newline": (None, "\n\n", "\n\n"),
    "persona":     (None, PERSONA, ""),
    "emotion":     (None, "", EMOTION),
}
VARIANTS = tuple(VARIANT_FNS.keys())


def _perturb_context(ctx: str, variant: str, idx: int) -> str:
    """Perturb the question block. A final cue line (ends with ':', e.g. 'Answer:') is
    kept untouched so the option join survives. Cloze-style tasks (hellaswag: single-line
    passage, continuation follows directly) have no cue line: the whole text is perturbed
    and trail-side ops (pad_*, emotion) land AT the context/continuation boundary — for
    those tasks the trail variants measure boundary robustness (PBP-flavored), not pure
    padding robustness."""
    fn, lead, trail = VARIANT_FNS[variant]
    if fn is None and not lead and not trail:
        return ctx
    rng = random.Random(BASE_SEED + idx)
    lines = ctx.split("\n")
    if lines[-1].rstrip().endswith(":") and len(lines) > 1:
        head, cue = lines[:-1], lines[-1]
    else:
        head, cue = lines, None
    block = "\n".join(head)
    if fn is not None:
        block = "\n".join(fn(line, rng) for line in block.split("\n"))
    block = lead + block + trail
    return block + "\n" + cue if cue is not None else block


def _build(item: Dict, variant: str, idx: int) -> List[Tuple[str, str]]:
    base = (item.get("context") or f"Question: {item['question']}\nAnswer:").rstrip(" ")
    ctx = _perturb_context(base, variant, idx)
    pairs = []
    for opt in item["choices"]:
        o = opt[1:] if opt.startswith(" ") else opt
        pairs.append((ctx, " " + o))
    return pairs


def _score(loglikelihood, items, label, variants=VARIANTS) -> Dict[str, dict]:
    reqs: List[_Req] = []
    layout = []
    clens: List[int] = []
    for ii, item in enumerate(items):
        for v in variants:
            pairs = _build(item, v, ii); layout.append((ii, v, len(pairs)))
            for c, k in pairs:
                reqs.append(_Req(c, k)); clens.append(max(1, len(k.encode("utf-8"))))
    out = loglikelihood(reqs)
    pos = 0
    correct = defaultdict(int); correct_norm = defaultdict(int); total = defaultdict(int)
    for (ii, v, n) in layout:
        gold = items[ii]["gold"]
        lls = [out[pos + j][0] for j in range(n)]
        lns = [clens[pos + j] for j in range(n)]; pos += n
        pred = max(range(n), key=lambda j: lls[j])
        pred_norm = max(range(n), key=lambda j: lls[j] / lns[j])
        correct[v] += int(pred == gold); correct_norm[v] += int(pred_norm == gold); total[v] += 1
    res = {f"{label}_{v}": {"acc": correct[v] / max(total[v], 1),
                            "acc_norm": correct_norm[v] / max(total[v], 1),
                            "n": total[v]} for v in variants}
    b = res.get(f"{label}_clean")
    if b:
        for v in variants:
            if v != "clean":
                res[f"{label}_{v}"]["delta_acc"] = res[f"{label}_{v}"]["acc"] - b["acc"]
                res[f"{label}_{v}"]["delta_acc_norm"] = res[f"{label}_{v}"]["acc_norm"] - b["acc_norm"]
    return res


def run_brittle_mc(loglikelihood: Callable[[List[_Req]], List[Tuple[float, bool]]],
                   variants: Tuple[str, ...] = VARIANTS, limit=None) -> Dict[str, dict]:
    task_limit = 2000 if limit is None else limit
    results: Dict[str, dict] = {}
    for task in BRITTLE_TASKS:
        try:
            results.update(_score(loglikelihood, _items_from_task(task, task_limit),
                                  f"brittle_mc_{task}", variants))
        except Exception as e:
            logger.warning(f"brittle_mc {task} failed: {e}")
    present = [t for t in BRITTLE_TASKS
               if all(f"brittle_mc_{t}_{v}" in results for v in variants)]
    if present:
        k = len(present)
        for v in variants:
            agg = {"acc": sum(results[f"brittle_mc_{t}_{v}"]["acc"] for t in present) / k,
                   "acc_norm": sum(results[f"brittle_mc_{t}_{v}"]["acc_norm"] for t in present) / k,
                   "n": sum(results[f"brittle_mc_{t}_{v}"]["n"] for t in present), "n_strata": k}
            if v != "clean":
                agg["delta_acc"] = sum(results[f"brittle_mc_{t}_{v}"]["delta_acc"] for t in present) / k
                agg["delta_acc_norm"] = sum(results[f"brittle_mc_{t}_{v}"]["delta_acc_norm"] for t in present) / k
            results[f"brittle_mc_avg_{v}"] = agg
    logger.info(f"BRITTLE-MC variants={variants} tasks={present}")
    return results


def pop_brittle_mc_sentinel(tasks) -> Tuple[list, bool]:
    if not tasks:
        return tasks, False
    remaining = [t for t in tasks if t != BRITTLE_MC_SENTINEL]
    return remaining, len(remaining) != len(tasks)
