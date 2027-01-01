#!/usr/bin/env python3
"""Failure-position probe for Chinese S-NIAH (teacher-forced, same model build as the eval).

Hooks the eval entry point (apps.aunet.eval for byte models, apps.main.eval for the Transformer): the stock
launch_eval builds the generator/EvalHarnessLM exactly as for the real S-NIAH score, and the lm-eval call is replaced
by this probe. For every item, prompt + answer is teacher-forced once and we record, at every answer position
(bytes for byte models, Llama-3 tokens for the Transformer): argmax == gold, log p(gold). Byte models additionally
record the top-3 predicted bytes at each answer position (re-runs the generator's prefill to keep the logits).

Item sets: items_zh.jsonl (3,000; SNIAH_ITEMS overrides the path) + controls built from the 1k cells (task x 250):
  nohay  : INSTRUCTION + needle + query, no haystack (pure copy from a ~100-byte context)
  shortq : 1k item with the question dropped; the prompt ends in "...{key}的特殊魔法{noun}是"
Output: <dump_dir>/probe.jsonl, one row per item.

  PROBE_FAMILY=byte|llama torchrun ... probe_sniah_zh.py config=... ckpt_dir=... dump_dir=...
"""
import json, os, sys
from pathlib import Path
import torch
Z = Path(__file__).resolve().parent
sys.path.insert(0, str(Z))
from dump_items_zh import INSTRUCTION, make_query  # noqa: E402

family = os.environ.get("PROBE_FAMILY", "byte")   # env, not argv: the forkserver re-imports this file


def control_items():
    if os.environ.get("PROBE_ITEMS"):                       # e.g. items_copy.jsonl (gen_copy_items.py): no controls
        return [json.loads(l) for l in open(Z / os.environ["PROBE_ITEMS"])]
    R = [json.loads(l) for l in open(os.environ.get("SNIAH_ITEMS", Z / "items_zh.jsonl"))]
    out = []
    for r in R:
        if r["length"] != 1024: continue
        noun = "UUID" if r["task"] == "sniah3" else "数字"
        k, v = r["key"], r["value"]
        needle = f"{k}的一个特殊魔法{noun}是{v}。"
        q_full = make_query(k, noun)
        q_short = f"{k}的特殊魔法{noun}是"
        assert r["prompt"].endswith("\n\n" + q_full)
        out.append({**r, "cond": f"{r['task']}/nohay", "prompt": f"{INSTRUCTION}\n\n{needle}\n\n{q_full}"})
        out.append({**r, "cond": f"{r['task']}/shortq", "prompt": r["prompt"][: -len(q_full)] + q_short})
    return R + out


def probe(wrap):
    gen = wrap.generator; tok = gen.tokenizer
    items = control_items()
    old = gen.max_gen_len; gen.max_gen_len = 1
    rows = []
    CH = 64
    for s in range(0, len(items), CH):
        chunk = items[s:s + CH]
        full = [it["prompt"] + it["answer"] for it in chunk]
        _, lls, greedy = gen.generate(full)
        tops = byte_top3(gen, full) if family == "byte" else [None] * len(chunk)
        for it, f, ll, gr, tp in zip(chunk, full, lls, greedy, tops):
            p_len = len(tok.encode(it["prompt"], add_bos=False, add_eos=False))
            n = len(tok.encode(f, add_bos=False, add_eos=False)) - p_len
            k = len(ll) - n
            g = gr[k:].tolist(); l = ll[k:].tolist()
            ids = tok.encode(f, add_bos=True, add_eos=False)[-n:]
            row = {kk: it.get(kk) for kk in ("task", "cond", "length", "depth", "key", "value", "off_first", "off_second")}
            row.update(n_units=n, greedy=[int(x) for x in g], logp=[round(x, 4) for x in l],
                       units=[tok.decode([i]) for i in ids], exact=int(all(g)),
                       first_fail=next((i for i, x in enumerate(g) if not x), -1))
            if tp is not None: row["top3"] = tp[-n:]
            rows.append(row)
        print(f"probe {min(s + CH, len(items))}/{len(items)}", flush=True)
    gen.max_gen_len = old
    return rows


@torch.inference_mode()
def byte_top3(gen, texts):
    """Re-run the generator's packed prefill (apps/aunet/generate.py::generate) to keep the logits: top-3 bytes
    at the last 64 prediction positions of each text."""
    from apps.main.generate import pack_prompts
    out = []
    for t in texts:
        p = gen.tokenizer.encode(t, add_bos=True, add_eos=False)
        packed, lengths = pack_prompts([p]); packed, lengths = packed.cuda(), lengths.cuda()
        lm = gen.regex_pool.get_levels_mask_prefill([p], size=gen.regex_buffer_size, force_first=True)
        lm = torch.tensor(lm, dtype=torch.long).unsqueeze(0).cuda()
        logits, _ = gen.prefill(packed.unsqueeze(0), lengths, lm)
        x = logits.squeeze(0)[:-1][-64:].float()
        tv, ti = x.log_softmax(-1).topk(3, -1)
        out.append([[[int(i), round(float(v), 3)] for i, v in zip(a, b)] for a, b in zip(ti.tolist(), tv.tolist())])
    return out


def fake_simple_evaluate(*args, model=None, **kw):
    wrap = model if model is not None else args[0]
    rows = probe(wrap)
    if int(os.environ.get("RANK", "0")) == 0:
        d = None
        for a in sys.argv:
            if a.startswith("dump_dir="): d = a.split("=", 1)[1]
        with open(f"{d}/{os.environ.get('PROBE_OUT', 'probe.jsonl')}", "w") as f:
            for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("wrote", f"{d}/{os.environ.get('PROBE_OUT', 'probe.jsonl')}", len(rows))
    return {"results": {}}


if __name__ == "__main__":
    if family == "byte":
        import apps.aunet.eval as E
    else:
        import apps.main.eval as E
    E.simple_evaluate = fake_simple_evaluate
    E.main()
