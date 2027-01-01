#!/usr/bin/env python3
"""Chinese S-NIAH-1/2/3 (RULER single needle), ported from the English setup (scripts/niah/niah_data.py).

Same design as English, translated:
  S-NIAH-1: repeated Chinese noise passage + 7-digit number
  S-NIAH-2: held-out fineweb2-zh text (no overlap with training) + 7-digit number
  S-NIAH-3: held-out fineweb2-zh text + UUID (8-4-4-4-12 lowercase hex)
Template (colon-free, boundary-consistent): the needle says "...是{value}。" and the query ends in "...是" (v2 query:
"请找出文中提到的{key}的特殊魔法{noun}。{key}的特殊魔法{noun}是", see make_query), and the
answer continuation is the bare value (no space; Chinese, no-space scoring as for the other ZH evals).
Needle inserted at the next sentence end (after 。！？ or newline) at/after cut = int(len(body) * depth)
(the Chinese counterpart of English "before the next space"). RNG draw order: key -> (essay start) -> value.

Cells (all "fit": largest haystack whose BOS + prompt + answer fits the budget) at 1k / 2k / 4k / 8k BYTES.
Chinese is ~3 B/char, so the English character-sized cells would be 3x longer in bytes; all cells are sized in
bytes. 8k = the byte models' 8,192-byte training window; every item is also checked to fit the Transformer's
2,482-token window (Llama-3 tokens incl. BOS) so the same items go to every model without truncation.
250 items per cell, needle depth (i + 0.5) / 250, one seed-0 RNG per (task, cell). 3 x 4 x 250 = 3,000 items.

  ZH_VAL=<held-out fineweb2-zh jsonl> AUNET_TOK=<llama3 tokenizer.model> python dump_items_zh.py --out items_zh.jsonl
"""
import argparse, json, os, random, sys
from collections import defaultdict
from pathlib import Path

ROOT = os.environ.get("AUNET_ROOT", "/path/to/workspace/AUNet")
LINGUA = os.environ.get("AUNET_LINGUA", f"{ROOT}/lingua")
# held-out fineweb2-zh shard (jsonl with a "text" field; no document shared with the training shards)
VAL = os.environ.get("ZH_VAL", "/path/to/workspace/data/fineweb2_zh/fineweb2_zh_heldout.val.jsonl")
TOK = os.environ.get("AUNET_TOK", f"{ROOT}/tokenizer/llama3/tokenizer.model")
LLAMA_MAX = 2482

TASKS = {"1": ("noise", "number"), "2": ("essay", "number"), "3": ("essay", "uuid")}
NOISE = "草是绿的。天是蓝的。太阳是黄的。我们出发吧。去了又回来。"          # RULER noise passage, translated
KEYS = ["森林", "港口", "蜡烛", "大理石", "引擎", "草地", "灯笼", "行星", "河流", "仙人掌",
        "小提琴", "鹅卵石", "冰川", "果园", "指南针", "灯塔", "灌木丛", "峡谷", "柳树", "船锚"]   # English keys, translated
INSTRUCTION = "下面的文本中隐藏着一些特殊的魔法数字。请记住它们，之后我会就这些数字向你提问。"   # "numbers" for UUID too, as RULER
ENDS = set("。！？\n")
QUERY_STYLE = os.environ.get("SNIAH_QUERY", "v2")
_pool = None


def essay_pool(min_chars=1_000_000):
    """Held-out docs (>= 200 chars) joined by newlines, until ~1M characters (~3 MB, as English)."""
    global _pool
    if _pool is None:
        texts, total = [], 0
        with open(VAL) as f:
            for line in f:
                t = json.loads(line).get("text", "").strip()
                if len(t) < 200: continue
                texts.append(t); total += len(t)
                if total >= min_chars: break
        _pool = "\n".join(texts)
    return _pool


def make_query(key, noun, style=None):
    """v2 (default): the question part must not contain the answer clause "...{noun}是", so "...是" occurs only in the
    needle -- as in English, where the question says "number for {key} mentioned" and only the needle and the answer
    clause say "number for {key} is". v1 ("...{noun}是什么？{key}...是") put "数字是" + "什么" in the question; byte
    models then copy "什" (induction on the nearest "数字是") while Llama-3 reads "是什么" as one token.
    The paper uses v2."""
    style = style or QUERY_STYLE
    if style == "v1":
        return f"文中提到的{key}的特殊魔法{noun}是什么？{key}的特殊魔法{noun}是"
    return f"请找出文中提到的{key}的特殊魔法{noun}。{key}的特殊魔法{noun}是"


def _uuid(rng):
    h = "0123456789abcdef"
    return "-".join("".join(rng.choice(h) for _ in range(n)) for n in (8, 4, 4, 4, 12))


def make_sample(target_chars, depth, rng, haystack_type, value_type, value_digits=7):
    key = rng.choice(KEYS)
    noun = "UUID" if value_type == "uuid" else "数字"
    body_target = max(target_chars, 30)
    if haystack_type == "essay":
        pool = essay_pool()
        start = rng.randint(0, max(0, len(pool) - body_target - 1))
        body = pool[start:start + body_target]                  # arbitrary start (may cut mid-sentence)
    else:
        body = (NOISE * (body_target // len(NOISE) + 3))[:body_target]
    value = _uuid(rng) if value_type == "uuid" else "".join(rng.choice("0123456789") for _ in range(value_digits))
    needle = f"{key}的一个特殊魔法{noun}是{value}。"
    cut = int(len(body) * depth)
    while 0 < cut < len(body) and body[cut - 1] not in ENDS:   # advance to just after the next sentence end
        cut += 1
    haystack = body[:cut] + needle + body[cut:]
    query = make_query(key, noun)
    prompt = f"{INSTRUCTION}\n\n{haystack}\n\n{query}"
    return {"prompt": prompt, "value": value, "answer": value, "key": key, "depth": depth}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["1", "2", "3"])
    ap.add_argument("--n", type=int, default=250)
    ap.add_argument("--fit", nargs="*", type=int, default=[1024, 2048, 4096, 8192])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, LINGUA)
    from lingua.tokenizer import build_tokenizer
    tok = build_tokenizer("tiktoken", TOK)
    nbytes = lambda s: 1 + len((s["prompt"] + s["answer"]).encode())
    ntok = lambda s: len(tok.encode(s["prompt"] + s["answer"], add_bos=True, add_eos=False))
    recs = []
    for task in a.tasks:
        ht, vt = TASKS[task]
        for B in a.fit:
            rng = random.Random(a.seed)
            for i in range(a.n):
                depth, state = (i + 0.5) / a.n, rng.getstate()
                def build(tc):
                    rng.setstate(state); return make_sample(tc, depth, rng, ht, vt)
                ok = lambda s: nbytes(s) <= B and ntok(s) <= LLAMA_MAX
                lo, hi = 30, B
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    if ok(build(mid)): lo = mid
                    else: hi = mid - 1
                s = build(lo); assert ok(s), (task, B, i)
                recs.append({"task": f"sniah{task}", "cond": f"sniah{task}/{B}", "length": B, "key": s["key"],
                             "depth": s["depth"], "prompt": s["prompt"], "value": s["value"], "answer": s["answer"],
                             "haystack_chars": lo, "scored_bytes_with_bos": nbytes(s), "llama_tokens_with_bos": ntok(s)})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for r in recs: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    st = defaultdict(list)
    for r in recs: st[r["cond"]].append((r["scored_bytes_with_bos"], r["llama_tokens_with_bos"]))
    print(f"wrote {len(recs)} -> {a.out}")
    for c, v in st.items():
        b = [x for x, _ in v]; t = [y for _, y in v]
        print(f"  {c:14s} n={len(v)}  bytes+BOS {min(b)}-{max(b)}  llama tok+BOS {min(t)}-{max(t)}")


if __name__ == "__main__":
    main()
