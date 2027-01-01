#!/usr/bin/env python3
"""S-NIAH-1/2/3 item generator (RULER single needle, colon-free template), as used in the paper.

Essential copy of scripts/niah/niah_data.py::make_sample restricted to tasks 1-3; it draws the same
RNG stream, so dump_items.py reproduces the paper items byte-for-byte (checked by verify_items.py).

Per item the RNG draws, in this order: key -> (essay start offset) -> value.
"""
from __future__ import annotations

import glob
import json
import os
import random

ROOT = os.environ.get("AUNET_ROOT", "/path/to/workspace/AUNet")
DCLM_GLOB = f"{ROOT}/data/dclm_baseline_1.0_2shards_shuffled/*.jsonl"   # first file, first ~3 MB of docs

TASKS = {                      # task -> (haystack type, value type)
    "1": ("noise", "number"),  # S-NIAH-1: repeated noise passage + 7-digit number
    "2": ("essay", "number"),  # S-NIAH-2: DCLM text slice        + 7-digit number
    "3": ("essay", "uuid"),    # S-NIAH-3: DCLM text slice        + UUID (8-4-4-4-12 hex)
}

NOISE = ("The grass is green. The sky is blue. The sun is yellow. "
         "Here we go. There and back again. ")                       # 90 B, repeated

KEYS = ["forest", "harbor", "candle", "marble", "engine", "meadow", "lantern",
        "planet", "river", "cactus", "violin", "pebble", "glacier", "orchard",
        "compass", "beacon", "thicket", "canyon", "willow", "anchor"]

# says "numbers" even for the UUID task (as in RULER)
INSTRUCTION = ("Some special magic numbers are hidden within the following text. "
               "Make sure to memorize them. I will quiz you about the numbers "
               "afterwards.")

_pool = None


def essay_pool(min_chars=3_000_000):
    """DCLM docs (>= 200 chars each) joined by blank lines, until ~3M characters."""
    global _pool
    if _pool is None:
        texts, total = [], 0
        with open(sorted(glob.glob(DCLM_GLOB))[0]) as f:
            for line in f:
                try:
                    t = json.loads(line).get("text", "").strip()
                except Exception:
                    continue
                if len(t) < 200:
                    continue
                texts.append(t)
                total += len(t)
                if total >= min_chars:
                    break
        _pool = "\n\n".join(texts)
    return _pool


def _uuid(rng):
    h = "0123456789abcdef"
    return "-".join("".join(rng.choice(h) for _ in range(n)) for n in (8, 4, 4, 4, 12))


def make_sample(target_chars, depth, rng, haystack_type, value_type, value_digits=7):
    """One item. `target_chars` = haystack body length in CHARACTERS (not total prompt bytes)."""
    key = rng.choice(KEYS)
    noun = "UUID" if value_type == "uuid" else "number"
    body_target = max(target_chars, 80 + 200)
    if haystack_type == "essay":
        pool = essay_pool()
        start = rng.randint(0, max(0, len(pool) - body_target - 1))
        body = pool[start:start + body_target]            # arbitrary start (may cut mid-word)
    else:
        body = (NOISE * (body_target // len(NOISE) + 3))[:body_target]
    value = _uuid(rng) if value_type == "uuid" else "".join(rng.choice("0123456789") for _ in range(value_digits))

    needle = f"One of the special magic {noun}s for {key} is {value}. "   # colon-free: "is {value}"
    cut = int(len(body) * depth)
    while 0 < cut < len(body) and body[cut] != " ":     # advance to the next space and insert BEFORE it
        cut += 1                                          # (needle is glued to the previous word: "TheOne of ...")
    haystack = body[:cut] + needle + body[cut:]
    query = (f"What is the special magic {noun} for {key} mentioned in the "
             f"provided text? The special magic {noun} for {key} is")
    prompt = f"{INSTRUCTION}\n\n{haystack}\n\n{query}"
    return {"prompt": prompt, "value": value, "answer": " " + value, "key": key, "depth": depth}


if __name__ == "__main__":
    for t, (ht, vt) in TASKS.items():
        s = make_sample(300, 0.5, random.Random(0), ht, vt)
        print(f"--- S-NIAH-{t}  value={s['value']}  prompt bytes={len(s['prompt'].encode())}")
        print(s["prompt"][:150].replace("\n", "\\n"), "...", s["prompt"][-100:].replace("\n", "\\n"))
