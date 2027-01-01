"""Parallel offline precompute of the segmentation cache (env REGEX_SEG_CACHE), GPU-free.

The byte-model loglikelihood eval is CPU-bound on per-request boundary segmentation
(RegexPool.get_levels_mask). This warms that cache *before* the eval, in parallel across cores, so
the real eval is all cache-hits -> GPU-bound (SM activates) and reproducible.

How it stays correct: a no-forward DummyLM is run through simple_evaluate (+ run_pbp/run_pbp_mc),
which exercises the EXACT same request generation as the real eval, recording every
(context, continuation). Each input is tokenized identically to generate()
(`tokenizer.encode(ctx+cont, add_bos=True, add_eos=False)`), so the cache keys match byte-for-byte.
Segmentation is then mapped across a multiprocessing pool (each worker rebuilds RegexPool from the
checkpoint's RegexArgs; cache disabled inside workers).

Usage:
  REGEX_SEG_CACHE=runs/seg_cache/rootgreedy.pkl \
  python -m apps.aunet.precompute_segcache ckpt_dir=<consolidated_ckpt> \
     tasks="[hellaswag_noise,boolq_typo,piqa_typo,arc_easy_typo,arc_challenge_typo,pbp,pbp_mc]" \
     limit=2000 procs=64 [include_path=lingua/eval_tasks]
"""
import os, sys, json, pickle, time
from multiprocessing import Pool
from typing import List, Tuple

from omegaconf import OmegaConf
from lm_eval import simple_evaluate
from lm_eval.api.model import LM
from lm_eval.tasks import TaskManager

from lingua.tokenizer import build_tokenizer
from lingua.args import dataclass_from_dict
from apps.aunet.data.regex_cutting import RegexPool, RegexArgs
from apps.aunet.eval_noise import expand_noise_tasks
from apps.aunet.eval_typo import expand_typo_tasks
from apps.aunet.eval_typo_ds import expand_typo_ds_tasks
from apps.aunet.eval_pbp import pop_pbp_sentinel, run_pbp, load_items
from apps.aunet.eval_pbp_mc import pop_pbp_mc_sentinel, run_pbp_mc


class _Recorder(LM):
    """No-forward LM: records every (context, continuation) seen, returns dummy scores."""
    def __init__(self):
        super().__init__()
        self.pairs = []
    def loglikelihood(self, requests, **kw):
        out = []
        for r in requests:
            ctx, cont = r.args[0], r.args[1]
            self.pairs.append((ctx, cont)); out.append((0.0, True))
        return out
    def loglikelihood_rolling(self, requests, **kw):
        for r in requests:
            self.pairs.append((r.args[0], ""));
        return [0.0] * len(requests)
    def generate_until(self, requests, **kw):
        return [""] * len(requests)


# worker globals (set via initializer so RegexArgs is built once per process)
_W = {}
def _winit(regex_args_dict):
    os.environ.pop("REGEX_SEG_CACHE", None)  # workers compute directly, no nested cache
    ra = dataclass_from_dict(RegexArgs, OmegaConf.create(regex_args_dict), strict=False)
    pool = RegexPool(ra)
    _W["pool"] = pool; _W["sig"] = pool._seg_sig; _W["mode"] = pool.bpe_online_mode

def _wseg(byte_tuple):
    pool = _W["pool"]
    mask = pool._compute_levels_mask(list(byte_tuple))
    return (_W["sig"], _W["mode"], byte_tuple), mask


def main():
    cfg = OmegaConf.from_cli(sys.argv[1:])
    ckpt = cfg.ckpt_dir
    tasks = OmegaConf.to_object(cfg.tasks) if "tasks" in cfg else []
    limit = cfg.get("limit", None)
    procs = int(cfg.get("procs", os.cpu_count() or 8))
    num_fewshot = cfg.get("num_fewshot", None)
    include_path = cfg.get("include_path", None)
    cache_path = os.environ.get("REGEX_SEG_CACHE")
    assert cache_path, "set REGEX_SEG_CACHE=<path.pkl>"

    params = OmegaConf.load(os.path.join(ckpt, "params.json"))
    tok = build_tokenizer(params.data.tokenizer.name, params.data.tokenizer.path)
    regex_args_dict = OmegaConf.to_container(params.data.regex, resolve=True)

    # expand the programmatic sentinels exactly as eval.py, and split out pbp/pbp_mc
    seed = 1234
    tasks = expand_noise_tasks(tasks, base_seed=seed)
    tasks = expand_typo_tasks(tasks, base_seed=seed)
    tasks = expand_typo_ds_tasks(tasks, base_seed=seed)
    tasks, run_pbp_flag = pop_pbp_sentinel(tasks)
    tasks, run_pbp_mc_flag = pop_pbp_mc_sentinel(tasks)

    rec = _Recorder()
    if tasks:
        tm = TaskManager(include_path=include_path) if include_path else None
        simple_evaluate(model=rec, tasks=tasks, limit=limit, num_fewshot=num_fewshot,
                        task_manager=tm, bootstrap_iters=0)
    if run_pbp_flag:
        run_pbp(rec.loglikelihood, load_items())
    if run_pbp_mc_flag:
        run_pbp_mc(rec.loglikelihood)
    print(f"[precompute] collected {len(rec.pairs)} (ctx,cont) requests")

    # tokenize identically to generate() and dedup
    seen = set()
    byte_seqs = []
    for ctx, cont in rec.pairs:
        bs = tuple(tok.encode(ctx + cont, add_bos=True, add_eos=False))
        if bs not in seen:
            seen.add(bs); byte_seqs.append(bs)
    print(f"[precompute] {len(byte_seqs)} unique byte-sequences -> segmenting on {procs} procs")

    t0 = time.time()
    cache = {}
    if os.path.exists(cache_path):
        try: cache = pickle.load(open(cache_path, "rb"))
        except Exception: cache = {}
    todo = [b for b in byte_seqs]  # worker recomputes; merge below (could pre-skip by key but sig set in worker)
    with Pool(procs, initializer=_winit, initargs=(regex_args_dict,)) as p:
        for k, v in p.imap_unordered(_wseg, todo, chunksize=64):
            cache[k] = v
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    tmp = cache_path + ".tmp"
    pickle.dump(cache, open(tmp, "wb")); os.replace(tmp, cache_path)
    print(f"[precompute] cache {len(cache)} entries -> {cache_path}  ({time.time()-t0:.0f}s on {procs} procs)")


if __name__ == "__main__":
    main()
