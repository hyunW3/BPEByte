#!/usr/bin/env python3
"""Repeated-string copy probe (no NIAH format): does the model copy a random string it has seen earlier in context?

Item: [~300 B held-out zh text] S [filler of D bytes of held-out zh text] S
The second S is the teacher-forced continuation (scored by probe_sniah_zh.py with PROBE_ITEMS=items_copy.jsonl).
Pure repetition, no cue: the first byte of the second copy is unpredictable, so copying is measured from the 2nd unit on.
  S types : digit (30 random digits) / hex (32 random lowercase hex chars)
  D       : 0, 256, 1024, 4096 bytes (filler cut at a character boundary from the S-NIAH essay pool)
  control : "unseen" -- the same layout with the FIRST copy removed (no-copy baseline)
100 items per (type, D) + 100 per (type, unseen) = 1,000 items. seed 0. Byte offsets of both copies are stored for the
stride-phase analysis. Every item fits 8,192 B and the Transformer's 2,482 tokens.
  python gen_copy_items.py
"""
import json, random, sys
from pathlib import Path
Z = Path(__file__).resolve().parent
sys.path.insert(0, str(Z))
from dump_items_zh import essay_pool, TOK, LINGUA  # noqa: E402
sys.path.insert(0, LINGUA)
from lingua.tokenizer import build_tokenizer  # noqa: E402


def cut_bytes(pool, rng, nbytes):
    """A slice of the pool with ~nbytes UTF-8 bytes (character boundary)."""
    if nbytes == 0: return ""
    s = rng.randint(0, len(pool) - nbytes - 1); out = []; b = 0
    for ch in pool[s:]:
        cb = len(ch.encode())
        if b + cb > nbytes: break
        out.append(ch); b += cb
    return "".join(out)


def main():
    rng = random.Random(0); pool = essay_pool(); tok = build_tokenizer("tiktoken", TOK)
    recs = []
    for typ, alpha, L in [("digit", "0123456789", 30), ("hex", "0123456789abcdef", 32)]:
        for cond in [0, 256, 1024, 4096, "unseen"]:
            for i in range(100):
                S = "".join(rng.choice(alpha) for _ in range(L))
                pre = cut_bytes(pool, rng, 300)
                D = 1024 if cond == "unseen" else cond
                mid = cut_bytes(pool, rng, D)
                first = "" if cond == "unseen" else S
                prompt = pre + first + mid
                o1 = 1 + len(pre.encode()) if first else -1            # +1 for BOS
                o2 = 1 + len(prompt.encode())
                nb = o2 + len(S)
                nt = len(tok.encode(prompt + S, add_bos=True, add_eos=False))
                assert nb <= 8192 and nt <= 2482, (nb, nt)
                recs.append({"task": f"copy_{typ}", "cond": f"copy_{typ}/{cond}", "length": D if cond != "unseen" else -1,
                             "depth": 0.0, "key": "", "value": S, "prompt": prompt, "answer": S,
                             "off_first": o1, "off_second": o2, "scored_bytes_with_bos": nb, "llama_tokens_with_bos": nt})
    with open(Z / "items_copy.jsonl", "w") as f:
        for r in recs: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("wrote", len(recs), "items; max bytes", max(r["scored_bytes_with_bos"] for r in recs),
          "max llama tokens", max(r["llama_tokens_with_bos"] for r in recs))


if __name__ == "__main__":
    main()
