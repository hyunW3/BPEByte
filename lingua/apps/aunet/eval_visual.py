"""
Visual / human-style character attacks on the MC robustness tasks.

Three published attacks, each re-implemented as a *random* perturber with a
replacement probability ``p`` so it can be swept like the other robustness axes:

  - viper    : VIPER-ICES (Eger et al., NAACL 2019). Each character is replaced
               with prob p by one of its top-20 neighbours in the official image-based
               character embedding space (``vce.normalized``), sampled proportionally
               to cosine similarity -- exactly ``viper_ices.py``.
  - badchars : Bad Characters homoglyphs (Boucher et al., IEEE S&P 2022). Each character
               that has an entry in Unicode ``intentional.txt`` (parsed as the official
               ``experiments/experiment.py`` does: a->Cyrillic а, o->Greek ο, ...) is
               replaced with prob p. The paper picks a budget of positions by differential
               evolution against a victim model; here the positions are random.
  - anthro   : ANTHRO (Le et al., ACL 2022 Findings). Each alphabetic word of >= 3 chars is
               replaced with prob p by one of its human-written variants from the public
               ANTHRO_Data_V1.0 dictionary (level=1, distance=1, strict=True); pure-case
               variants are dropped. The paper's victim-guided greedy search is not used.

The neighbour tables are pre-extracted from the official assets into small JSON files under
``$VISUAL_ATTACK_DIR`` (default ``AUNet/runs/_data/visual_attacks``) so every model family sees
byte-identical text without gensim/spacy in its venv.

Per attack, the same RNG stream is used for every p (two uniforms drawn per unit: one gates,
one picks the replacement), so perturbations are nested across p: whatever p=0.1 changes,
p=0.5 changes identically.

Sentinels (in harness.tasks): ``<task>_visual`` for task in hellaswag / arc_easy /
arc_challenge / piqa / winogrande / boolq expands to ``<task>_visual_<attack>_p<NN>_<target>``
over ATTACKS x VISUAL_PROBS x VISUAL_TARGETS (BoolQ: prompt only). ``mnli_badchars`` expands to
the officially released Bad Characters MNLI homoglyph set (500 dev-matched items, untargeted,
budgets 0..10) scored with lm-eval's ``mnli`` prompt.

Env knobs: VISUAL_PROBS (default "0.1,0.5"), VISUAL_TARGETS (default "prompt,both"),
VISUAL_ATTACKS (default "viper,badchars,anthro"), BADCHARS_MNLI_BUDGETS (default all).
"""

import copy
import functools
import json
import os
import random
import re
from typing import Dict, List

from apps.aunet import eval_noise as en

ATTACK_DIR = os.environ.get("VISUAL_ATTACK_DIR", "/path/to/workspace/AUNet/runs/_data/visual_attacks")
ATTACKS = [a for a in os.environ.get("VISUAL_ATTACKS", "viper,badchars,anthro").split(",") if a]
PROBS = [float(x) for x in os.environ.get("VISUAL_PROBS", "0.1,0.5").split(",") if x]
TARGETS = [t for t in os.environ.get("VISUAL_TARGETS", "prompt,both").split(",") if t]
# Disjoint from eval_noise's 0..4 strategy codes; shared across p of one attack (nesting).
_ATTACK_CODE = {"viper": 101, "badchars": 102, "anthro": 103}
_WORD = re.compile(r"[A-Za-z]+")


@functools.lru_cache(None)
def _table(name):
    return json.load(open(os.path.join(ATTACK_DIR, name), encoding="utf-8"))


def _viper(text, rng, p):
    tab = _table("viper_ices_top20.json")
    out = []
    for c in text:
        u, k = rng.random(), rng.random()
        nb = tab.get(c)
        if nb and u < p:
            tot = sum(w for _, w in nb)
            acc, pick = 0.0, nb[-1][0]
            for ch, w in nb:
                acc += w / tot
                if k < acc:
                    pick = ch
                    break
            out.append(pick)
        else:
            out.append(c)
    return "".join(out)


def _badchars(text, rng, p):
    tab = _table("badchars_homoglyphs.json")
    out = []
    for c in text:
        u, k = rng.random(), rng.random()
        h = tab.get(c)
        out.append(h[int(k * len(h))] if h and u < p else c)
    return "".join(out)


def _anthro(text, rng, p):
    tab = _table("anthro_v1_l1d1.json")

    def sub(m):
        w = m.group(0)
        u, k = rng.random(), rng.random()
        v = tab.get(w) if len(w) >= 3 else None
        return v[int(k * len(v))] if v and u < p else w
    return _WORD.sub(sub, text)


_FNS = {"viper": _viper, "badchars": _badchars, "anthro": _anthro}


def strategy_name(attack, p):
    return f"{attack}_p{int(round(p * 100)):02d}"


def _register():
    """Expose each (attack, p) to eval_noise's per-task process_docs builders, which look
    strategies up in ``_NOISE_FNS`` / ``_STRATEGY_CODE``. ``STRATEGIES`` is NOT touched, so the
    noise suite, its seeds and its averages are unchanged."""
    for a in _FNS:
        for p in PROBS:
            s = strategy_name(a, p)
            en._NOISE_FNS[s] = functools.partial(_FNS[a], p=p)
            en._STRATEGY_CODE[s] = _ATTACK_CODE[a]


# task -> (process_docs maker, metric key, allowed targets)
_SPECS = {
    "hellaswag": (en._make_process_docs, "acc_norm,none", None),
    "arc_easy": (en._make_process_docs_arc, "acc_norm,none", None),
    "arc_challenge": (en._make_process_docs_arc, "acc_norm,none", None),
    "piqa": (en._make_process_docs_piqa, "acc_norm,none", None),
    "winogrande": (en._make_process_docs_winogrande, "acc,none", None),
    "boolq": (en._make_process_docs_boolq, "acc,none", ("prompt",)),
}


def variant_name(task, strategy, target):
    return f"{task}_visual_{strategy}_{target}"


def _targets(task):
    allowed = _SPECS[task][2]
    return [t for t in TARGETS if allowed is None or t in allowed]


def _load_base(base_task):
    from lm_eval.tasks import TaskManager
    tm = TaskManager()
    try:
        task = tm.load_task_or_group([base_task])[base_task]
    except AttributeError:
        task = tm.load(base_task)["tasks"][base_task]
    base_dict = task.config.to_dict()
    # to_dict() stringifies callables; the live functions are config attributes.
    callables = {k: getattr(task.config, k) for k in base_dict
                 if callable(getattr(task.config, k, None))}
    return task, base_dict, callables


def build_visual_tasks(task, base_seed=0) -> List:
    from lm_eval.api.task import ConfigurableTask
    _register()
    make_pd = _SPECS[task][0]
    base, base_dict, callables = _load_base(task)
    out = []
    for a in ATTACKS:
        for p in PROBS:
            s = strategy_name(a, p)
            for tg in _targets(task):
                cfg = copy.deepcopy(base_dict)
                cfg.update(callables)
                cfg["task"] = variant_name(task, s, tg)
                cfg["process_docs"] = make_pd(base.config.process_docs, s, tg, base_seed)
                out.append(ConfigurableTask(config=cfg))
    return out


# ---------------------------------------------------------------------------------------- #
# Bad Characters official MNLI release (results/adversarial-examples.json,                  #
# mnli_homoglyphs_untargeted). Converted to jsonl with GLUE labels (= 2 - fairseq index;      #
# verified 500/500 against nyu-mll/glue validation_matched).                                 #
# ---------------------------------------------------------------------------------------- #
MNLI_SENTINEL = "mnli_badchars"
MNLI_EXP = "mnli_homoglyphs_untargeted"
MNLI_BUDGETS = [int(b) for b in os.environ.get("BADCHARS_MNLI_BUDGETS", "0,1,2,3,4,5,10").split(",") if b]


def mnli_variant_name(b):
    return f"{MNLI_SENTINEL}_homoglyphs_b{b}"


def build_mnli_badchars_tasks() -> List:
    from lm_eval.api.task import ConfigurableTask
    _base, base_dict, callables = _load_base("mnli")
    out = []
    for b in MNLI_BUDGETS:
        cfg = copy.deepcopy(base_dict)
        cfg.update(callables)
        cfg.update(task=mnli_variant_name(b), dataset_path="json", dataset_name=None,
                   dataset_kwargs={"data_files": {"validation": os.path.join(
                       ATTACK_DIR, "badchars_mnli", f"{MNLI_EXP}_b{b}.jsonl")}},
                   training_split=None, validation_split="validation", test_split=None,
                   fewshot_split=None)
        cfg.pop("process_docs", None)
        out.append(ConfigurableTask(config=cfg))
    return out


def expand_visual_tasks(tasks, base_seed=0):
    if not tasks:
        return tasks
    out = []
    for t in tasks:
        if isinstance(t, str) and t.endswith("_visual") and t[: -len("_visual")] in _SPECS:
            out.extend(build_visual_tasks(t[: -len("_visual")], base_seed))
        elif t == MNLI_SENTINEL:
            out.extend(build_mnli_badchars_tasks())
        else:
            out.append(t)
    return out


def summarize_visual(results: Dict) -> Dict:
    """``<task>_visual_<attack>_pNN`` (mean over targets) and ``<task>_visual_avg``."""
    extra = {}
    for task, (_mk, mkey, _al) in _SPECS.items():
        allv = []
        for a in ATTACKS:
            for p in PROBS:
                s = strategy_name(a, p)
                v = [results[n][mkey] for n in (variant_name(task, s, tg) for tg in _targets(task))
                     if isinstance(results.get(n), dict) and mkey in results[n]]
                if v:
                    extra[f"{task}_visual_{s}"] = {mkey: sum(v) / len(v), "n_variants": len(v)}
                    allv.extend(v)
        if allv:
            extra[f"{task}_visual_avg"] = {mkey: sum(allv) / len(allv), "n_variants": len(allv)}
    return extra
