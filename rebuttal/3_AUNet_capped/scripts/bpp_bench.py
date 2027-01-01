#!/usr/bin/env python3
"""B/patch on the Despace benchmark inputs, clean vs. despaced (CPU, no model): the B/patch column of tab:aunet_capped.

Texts: rows {group: downstream|despace, bench, key, text} with downstream/<task> = clean context + gold answer and
despace/<task> = the eval_despace_mc `despaceall` form (context and options despaced), first 2,000 items per task.
This is the text file of scripts/probes/patch_stats/export_texts.py (reports/patch_stats/texts.jsonl);
export_fullset_texts.py writes the same rows for the full item sets.
Each item is cut with the given data.regex through the training tokenize() (BOS + bytes + EOS); patch starts are
the mask > 0 positions over the raw bytes (BOS / EOS excluded, the first byte always starts a patch);
B/patch = pooled bytes / patches, over the 4 tasks (HellaSwag, ARC-Easy, ARC-Challenge, PIQA) and over the 3 tasks
of the 100M ablation (HellaSwag, ARC-Easy, PIQA).

Run from a lingua tree (for the cap rules: a tree patched by ../patch_maxlen.py):
  python bpp_bench.py <texts.jsonl> <out.json> <tag>=<params.json | config.yaml> ...
A cap sweep needs one params.json per cap (copy the AUNet params.json and set data.regex.max_patch_bytes / word_max_chars).
"""
import json, sys, collections
import numpy as np
sys.path.insert(0, ".")
from apps.aunet.data.data import tokenize
from apps.aunet.data.regex_cutting import RegexArgs
from apps.aunet.generate import _resolve_bpe_tokenizer_path
from lingua.args import dataclass_from_dict
TASKS = ("hellaswag", "arc_easy", "arc_challenge", "piqa")
def load_cfg(p):
    if p.endswith(".json"): d = json.load(open(p))
    else:
        import yaml; d = yaml.safe_load(open(p))
    return d["data"]["regex"]
rows = [r for r in map(json.loads, open(sys.argv[1])) if r["group"] in ("downstream", "despace") and r["bench"] in TASKS]
out = {}
for arg in sys.argv[3:]:
    tag, p = arg.split("=", 1)
    rargs = dataclass_from_dict(RegexArgs, load_cfg(p), strict=False)
    if rargs.bpe_tokenizer_path is not None: rargs.bpe_tokenizer_path = _resolve_bpe_tokenizer_path(rargs.bpe_tokenizer_path, None)
    acc = collections.defaultdict(lambda: [0, 0, collections.Counter()])   # (group, bench) -> bytes, patches, length histogram
    for r, (tn, _) in zip(rows, tokenize(((dict(text=r["text"]), None) for r in rows), add_bos=True, add_eos=True,
                                         tokenizer_type="bytes", regex=rargs)):
        n = len(r["text"].encode("utf-8")); m = np.array(tn[1][1:1 + n]) > 0; m[0] = True
        st = np.flatnonzero(m); lens = np.diff(np.append(st, n))
        a = acc[(r["group"], r["bench"])]; a[0] += n; a[1] += len(st); a[2].update(lens.tolist())
    res = {}
    for g in ("downstream", "despace"):
        for name, ts in (("4task", TASKS), ("3task", ("hellaswag", "arc_easy", "piqa"))):
            if not all(acc[(g, t)][1] for t in ts): continue   # task absent from the texts (e.g. a full-set file without ARC-Challenge)
            T = sum(acc[(g, t)][0] for t in ts); M = sum(acc[(g, t)][1] for t in ts); h = collections.Counter()
            for t in ts: h.update(acc[(g, t)][2])
            L = np.array(sorted(h)); C = np.array([h[l] for l in L]); cdf = np.cumsum(C) / C.sum()
            res[f"{g}_{name}"] = {"bpp": T / M, "p95": int(L[np.searchsorted(cdf, .95)]), "max": int(L[-1]), "T": T, "M": M}
        res[f"{g}_per_task"] = {t: acc[(g, t)][0] / acc[(g, t)][1] for t in TASKS if acc[(g, t)][1]}
    out[tag] = res
    print(tag, " ".join(f"{k} {v['bpp']:.3f}(p95 {v['p95']})" for k, v in res.items() if "per_task" not in k), flush=True)
json.dump(out, open(sys.argv[2], "w"), indent=1)
