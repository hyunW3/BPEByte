"""Few-shot probe: why does few-shot help the byte models more than Llama?

Bypasses simple_evaluate (like run_robust_aligned) and scores lm-eval task docs directly through
wrap.loglikelihood / generator.generate, so the few-shot demonstrations can be controlled and
every per-item, per-choice loglikelihood is kept (the canonical byte-model evals never logged
samples, so paired tests were impossible).

Two modes:

* ``score``  -- for each (task, k, seed, variant) cond, score every eval doc; write
  ``<out_dir>/<task>/k{k}_s{seed}_{variant}.jsonl`` with per-choice ll + char/byte lengths.
  Variants (only the DEMONSTRATIONS change, the eval doc is untouched unless noted):
    gold         exact lm-eval prompt (asserted equal to task.fewshot_context)
    randlabel    each demo's answer replaced by a uniformly random choice      (Min et al. 2022)
    wronglabel   each demo's answer replaced by a random WRONG choice
    typo         ~8% char-level typos in each demo's question text (answers intact)
    contentfree  (boolq only) eval doc's passage/question -> "N/A"; demos gold (Zhao et al. 2021)
  Demos are sampled exactly as lm-eval does (stateful Random(seed) over docs in order), so every
  variant of a (k, seed) sees the same demo docs.

* ``posloss`` -- k-shot gold prompts + gold answer, one forward each; per-segment NLL (bytes,
  nats) for every demo's passage / question / cue ("\\nAnswer:") / answer / delimiter, plus
  128-byte position bins. Llama token NLL is attributed to the segment holding the token's
  last byte (straddling tokens are counted). Written to ``<out_dir>/<task>/posloss_k{k}_s{seed}.jsonl``.

Usage (single GPU):
    CUDA_VISIBLE_DEVICES=2 torchrun --nproc-per-node 1 --master-port 29731 \\
        apps/aunet/fewshot_probe.py --family aunet --ckpt_dir .../consolidated \\
        --out_dir .../fewshot_probe/root_greedy --mode score --tasks boolq \\
        --conds 0:1234:gold,5:1234:gold,5:1234:randlabel
"""
import argparse
import json
import logging
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("fewshot_probe")


class _Req:
    __slots__ = ("args",)

    def __init__(self, context: str, continuation: str):
        self.args = (context, continuation)


# ------------------------------------------------------------------------ model --
def load_wrap(family: str, ckpt_dir: str, max_tokens: int):
    import torch
    from lingua.distributed import DistributedArgs, setup_torch_distributed
    if not torch.distributed.is_initialized():
        setup_torch_distributed(DistributedArgs())
    if family == "aunet":
        from apps.aunet.eval import EvalHarnessLM
        from apps.aunet.generate import (
            PackedHierarchicalCausalTransformerGenerator,
            PackedHierarchicalCausalTransformerGeneratorArgs,
            load_consolidated_model_and_tokenizer,
        )
        from apps.aunet.hierarchical import HierarchicalTransformer, HierarchicalArgs
        model, tokenizer, regex_pool, _ = load_consolidated_model_and_tokenizer(
            ckpt_dir, model_cls=HierarchicalTransformer, model_args_cls=HierarchicalArgs)
        model.eval()
        gargs = PackedHierarchicalCausalTransformerGeneratorArgs(
            temperature=0.0, max_gen_len=1, max_tokens=max_tokens, dtype="bf16", device="cuda")
        generator = PackedHierarchicalCausalTransformerGenerator(gargs, model, tokenizer, regex_pool)
    else:
        from apps.main.eval import EvalHarnessLM
        from apps.main.generate import (
            PackedCausalTransformerGenerator,
            PackedCausalTransformerGeneratorArgs,
            load_consolidated_model_and_tokenizer,
        )
        from apps.main.transformer import LMTransformer, LMTransformerArgs
        model, tokenizer, _ = load_consolidated_model_and_tokenizer(
            ckpt_dir, model_cls=LMTransformer, model_args_cls=LMTransformerArgs)
        model.eval()
        gargs = PackedCausalTransformerGeneratorArgs(
            temperature=0.0, max_gen_len=1, max_tokens=max_tokens, dtype="bf16", device="cuda")
        generator = PackedCausalTransformerGenerator(gargs, model, tokenizer)
    return EvalHarnessLM(generator), generator


def max_prompt_len(generator) -> int:
    """Same formula as the generators' silent LEFT-truncation; prompts longer than this are cut."""
    m = generator.model
    max_seqlen = getattr(m, "max_seqlen", None) or generator.max_tokens
    return generator.max_prompt_len or min(max_seqlen - 1, generator.max_tokens - 1)


# ------------------------------------------------------------------------- task --
def get_task(name: str):
    from lm_eval.tasks import TaskManager
    t = TaskManager().load_task_or_group(name)
    if isinstance(t, dict):
        t = t[name]
    return t


def eval_docs(t) -> List[dict]:
    return list(t.eval_docs)


def _gold_index(t, doc, choices):
    g = t.doc_to_target(doc)
    if isinstance(g, int):
        return g
    if isinstance(g, str) and g in choices:
        return choices.index(g)
    return int(g)


def sample_demos(t, docs: List[dict], k: int, seed: int) -> List[List[dict]]:
    """Exactly lm-eval's draw: one stateful Random(seed) consumed doc by doc, in doc order."""
    if k == 0:
        return [[] for _ in docs]
    t.set_fewshot_seed(seed)
    same_split = t.fewshot_cfg.split == t.config.test_split
    return [list(t.sampler.sample(n=k, eval_doc=d if same_split else None)) for d in docs]


_KEYS = "qwertyuiopasdfghjklzxcvbnm"


def _typo(text: str, rng: random.Random, rate: float = 0.08) -> str:
    out = []
    for ch in text:
        if ch.isalpha() and rng.random() < rate:
            op = rng.randrange(4)
            if op == 0:            # delete
                continue
            if op == 1:            # substitute
                out.append(rng.choice(_KEYS))
                continue
            if op == 2:            # insert
                out.append(ch + rng.choice(_KEYS))
                continue
            if out and out[-1].isalpha():  # swap with previous
                prev = out.pop()
                out.append(ch + prev)
                continue
        out.append(ch)
    return "".join(out)


def render_demo(t, fs: dict, variant: str, rng: random.Random) -> List[Tuple[str, str]]:
    """Return the demo as labelled pieces [(label, text), ...] whose concatenation is the demo
    turn lm-eval renders: q + tgt_delim + answer + fewshot_delim."""
    cfg = t.fewshot_cfg
    tgt, few = cfg.target_delimiter, cfg.fewshot_delimiter
    c = list(t.doc_to_choice(fs, cfg.doc_to_choice)) if cfg.doc_to_choice else None
    if t.multiple_input:  # winogrande: q = gold-filled prefix, a = shared suffix
        gi = t.doc_to_text(fs, cfg.doc_to_text)
        if variant == "randlabel":
            gi = rng.randrange(len(c))
        elif variant == "wronglabel":
            gi = rng.choice([i for i in range(len(c)) if i != gi])
        q, a = c[gi], t.doc_to_target(fs, cfg.doc_to_target)
    else:
        q = t.doc_to_text(fs, cfg.doc_to_text)
        a = t.doc_to_target(fs, cfg.doc_to_target)
        if c and isinstance(a, int):
            ai = a
            if variant == "randlabel":
                ai = rng.randrange(len(c))
            elif variant == "wronglabel":
                ai = rng.choice([i for i in range(len(c)) if i != a])
            a = c[ai]
        elif isinstance(a, list):
            a = a[0]
    if variant == "typo":
        q = _typo(q, rng)
    pieces = []
    # split q into body / cue (last line, e.g. "Answer:") and, for QA formats, passage / question
    nl = q.rfind("\n")
    body, cue = (q[:nl], q[nl:]) if nl > 0 else (q, "")
    qi = body.rfind("\nQuestion:")
    if qi > 0:
        pieces += [("passage", body[:qi]), ("question", body[qi:])]
    else:
        pieces.append(("body", body))
    if cue:
        pieces.append(("cue", cue))
    pieces += [("answer", tgt + a), ("delim", few)]
    return pieces


def build_item(t, doc: dict, demos: List[dict], variant: str, rng: random.Random) -> Dict:
    demo_text = "".join(txt for fs in demos for _, txt in render_demo(t, fs, variant, rng))
    tgt = t.config.target_delimiter
    if t.multiple_input:
        gold = t.doc_to_text(doc)
        ctxs = [demo_text + x for x in t.doc_to_choice(doc)]
        cont = tgt + t.doc_to_target(doc)
        reqs = [(c, cont) for c in ctxs]
        choices = list(t.doc_to_choice(doc))
    else:
        q = t.doc_to_text(doc)
        if variant == "contentfree":
            q = "N/A\nQuestion: N/A?\nAnswer:"
        choices = list(t.doc_to_choice(doc))
        gold = _gold_index(t, doc, choices)
        reqs = [(demo_text + q, tgt + ch) for ch in choices]
    return {"reqs": reqs, "choices": choices, "gold": gold}


def check_against_lm_eval(t, docs, demos_by_doc, seed, k, n=200):
    """Our gold rendering must equal lm-eval's own fewshot_context for the same draw."""
    if k == 0:
        return
    ref_demos = sample_demos(t, docs[:n], k, seed)  # re-draw from the same seed
    assert ref_demos == demos_by_doc[:n], "demo draw differs from lm-eval's sampler"
    t.set_fewshot_seed(seed)
    for i, d in enumerate(docs[:n]):
        ref = t.fewshot_context(d, k)
        mine = build_item(t, d, demos_by_doc[i], "gold", random.Random(0))
        ours = [r[0] for r in mine["reqs"]]
        if isinstance(ref, list):
            assert ref == ours, f"doc {i}: multiple-input context mismatch"
        else:
            assert ref == ours[0], f"doc {i}: context mismatch\n--- lm-eval\n{ref[-300:]}\n--- ours\n{ours[0][-300:]}"
    logger.info(f"  rendering == lm-eval fewshot_context on {min(n, len(docs))} docs (k={k}, seed={seed})")


# ---------------------------------------------------------------------- score mode --
def run_score(wrap, generator, task_name, conds, out_dir: Path, limit, chunk: int):
    t = get_task(task_name)
    docs = eval_docs(t)
    if limit:
        docs = docs[:limit]
    tok = generator.tokenizer
    mpl = max_prompt_len(generator)
    (out_dir / task_name).mkdir(parents=True, exist_ok=True)
    demo_cache = {}
    for k, seed, variant in conds:
        if variant == "contentfree" and task_name != "boolq":
            continue
        if k == 0 and variant in ("randlabel", "wronglabel", "typo"):
            continue
        path = out_dir / task_name / f"k{k}_s{seed}_{variant}.jsonl"
        if path.exists():
            logger.info(f"skip existing {path}")
            continue
        if (k, seed) not in demo_cache:
            demo_cache[(k, seed)] = sample_demos(t, docs, k, seed)
            check_against_lm_eval(t, docs, demo_cache[(k, seed)], seed, k)
        demos = demo_cache[(k, seed)]
        rng = random.Random(f"{task_name}|{k}|{seed}|{variant}")
        items = [build_item(t, d, demos[i], variant, rng) for i, d in enumerate(docs)]
        flat = [(i, j, c, x) for i, it in enumerate(items) for j, (c, x) in enumerate(it["reqs"])]
        lens = [len(tok.encode(c + x, add_bos=True, add_eos=False)) for _, _, c, x in flat]
        n_trunc = sum(L > mpl for L in lens)
        trunc_docs = {i for (i, _, _, _), L in zip(flat, lens) if L > mpl}
        if n_trunc:
            logger.warning(f"  {n_trunc}/{len(flat)} requests exceed max_prompt_len={mpl} (would be left-truncated)")
        t0 = time.time()
        lls = []
        for s in range(0, len(flat), chunk):
            part = flat[s:s + chunk]
            lls += [r[0] for r in wrap.loglikelihood([_Req(c, x) for _, _, c, x in part])]
            logger.info(f"  {task_name} k={k} s={seed} {variant}: {min(s + chunk, len(flat))}/{len(flat)} "
                        f"({time.time() - t0:.0f}s)")
        per = [[None] * len(it["reqs"]) for it in items]
        for (i, j, _, _), ll in zip(flat, lls):
            per[i][j] = ll
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w") as f:
            for i, it in enumerate(items):
                conts = [x for _, x in it["reqs"]]
                f.write(json.dumps({
                    "i": i, "gold": it["gold"], "ll": per[i],
                    "clen": [len(ch) for ch in it["choices"]],          # lm-eval acc_norm denominator
                    "cbytes": [len(x.encode()) for x in conts],          # continuation bytes
                    "ctx_bytes": len(it["reqs"][0][0].encode()),
                    "trunc": i in trunc_docs,
                }) + "\n")
        os.replace(tmp, path)
        acc = sum(max(range(len(p)), key=lambda j: p[j]) == it["gold"] for p, it in zip(per, items)) / len(items)
        logger.info(f"  -> {path.name}: acc={acc:.4f} n={len(items)} ({time.time() - t0:.0f}s)")


# -------------------------------------------------------------------- posloss mode --
def token_byte_lengths(generator, family: str, text: str, ids: List[int]) -> List[int]:
    n_bytes = len(text.encode())
    if family == "main":
        tkt = generator.tokenizer.tkt_model
        bl = [len(tkt.decode_single_token_bytes(i)) for i in ids]
    else:
        bl = [1] * len(ids)
    assert sum(bl) == n_bytes, f"token bytes {sum(bl)} != text bytes {n_bytes}"
    return bl


def run_posloss(generator, family, task_name, k, seed, out_dir: Path, limit, chunk: int, bin_bytes=128):
    t = get_task(task_name)
    docs = eval_docs(t)[: limit or None]
    demos = sample_demos(t, docs, k, seed)
    check_against_lm_eval(t, docs, demos, seed, k, n=50)
    path = out_dir / task_name / f"posloss_k{k}_s{seed}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        logger.info(f"skip existing {path}")
        return
    rng = random.Random(0)
    texts, spans_all = [], []
    for i, d in enumerate(docs):
        pieces = []
        for di, fs in enumerate(demos[i]):
            pieces += [(lab, txt, di) for lab, txt in render_demo(t, fs, "gold", rng)]
        it = build_item(t, d, demos[i], "gold", rng)
        ctx, cont = it["reqs"][it["gold"]] if not t.multiple_input else it["reqs"][it["gold"]]
        eval_ctx = ctx[len("".join(p[1] for p in pieces)):]
        pieces += [("eval_ctx", eval_ctx, k), ("eval_answer", cont, k)]
        text = "".join(p[1] for p in pieces)
        spans, pos = [], 0
        for lab, txt, di in pieces:
            b = len(txt.encode())
            spans.append((lab, di, pos, pos + b))
            pos += b
        texts.append(text)
        spans_all.append(spans)
    tok = generator.tokenizer
    mpl = max_prompt_len(generator)
    saved = generator.max_gen_len
    generator.max_gen_len = 1
    t0 = time.time()
    with open(path.with_suffix(".tmp"), "w") as f:
        for s in range(0, len(texts), chunk):
            batch = texts[s:s + chunk]
            ids_b = [tok.encode(x, add_bos=False, add_eos=False) for x in batch]
            _, lls, _ = generator.generate(batch)
            for off, (text, ids, ll) in enumerate(zip(batch, ids_b, lls)):
                i = s + off
                if len(ids) + 1 > mpl:  # left-truncated by the generator: offsets no longer align
                    f.write(json.dumps({"i": i, "trunc": True}) + "\n")
                    continue
                trunc = False
                ll = ll.float().cpu().tolist()
                assert len(ll) == len(ids), f"ll len {len(ll)} != ids {len(ids)}"
                bl = token_byte_lengths(generator, family, text, ids)
                ends, e = [], 0
                for b in bl:
                    e += b
                    ends.append(e)
                seg = [{"lab": lab, "demo": di, "bytes": b1 - b0, "nll": 0.0, "ntok": 0, "straddle": 0}
                       for lab, di, b0, b1 in spans_all[i]]
                bounds = [(b0, b1) for _, _, b0, b1 in spans_all[i]]
                bins = {}
                si = 0
                for start_tok, (end, lp) in enumerate(zip(ends, ll)):
                    start = end - bl[start_tok]
                    while bounds[si][1] < end:
                        si += 1
                    seg[si]["nll"] -= lp
                    seg[si]["ntok"] += 1
                    if start < bounds[si][0]:
                        seg[si]["straddle"] += 1
                    bkey = (end - 1) // bin_bytes
                    bb = bins.setdefault(bkey, [0.0, 0])
                    bb[0] -= lp
                    bb[1] += bl[start_tok]
                f.write(json.dumps({"i": i, "trunc": trunc, "n_bytes": ends[-1], "segs": seg,
                                    "bins": {str(b): v for b, v in sorted(bins.items())}}) + "\n")
            logger.info(f"  posloss {task_name} k={k}: {min(s + chunk, len(texts))}/{len(texts)} ({time.time() - t0:.0f}s)")
    generator.max_gen_len = saved
    os.replace(path.with_suffix(".tmp"), path)


# --------------------------------------------------------------------------- main --
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=["aunet", "main"], required=True)
    ap.add_argument("--ckpt_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--mode", choices=["score", "posloss"], default="score")
    ap.add_argument("--tasks", default="boolq")
    ap.add_argument("--conds", default="5:1234:gold", help="score: k:seed:variant,...")
    ap.add_argument("--k", type=int, default=5, help="posloss: shots")
    ap.add_argument("--seed", type=int, default=1234, help="posloss: fewshot seed")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--chunk", type=int, default=4000)
    ap.add_argument("--max_tokens", type=int, default=16384)
    args = ap.parse_args()

    wrap, generator = load_wrap(args.family, args.ckpt_dir, args.max_tokens)
    logger.info(f"loaded {args.ckpt_dir} (family={args.family}); max_prompt_len={max_prompt_len(generator)}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "meta.json", "w") as f:
        json.dump(vars(args), f, indent=1)
    for task in args.tasks.split(","):
        if args.mode == "score":
            conds = []
            for c in args.conds.split(","):
                k, s, v = c.split(":")
                conds.append((int(k), int(s), v))
            run_score(wrap, generator, task, conds, out_dir, args.limit, args.chunk)
        else:
            run_posloss(generator, args.family, task, args.k, args.seed, out_dir, args.limit,
                        chunk=min(args.chunk, 256))
    logger.info("done")


if __name__ == "__main__":
    main()
