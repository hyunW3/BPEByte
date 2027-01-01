"""Corpus-scale cut-point generator for the Prompt Boundary Problem eval (Experiment A/C).

Turns real text into PBP items ``{stratum, prefix, boundary, word}`` consumable by
``apps.aunet.eval_pbp.run_pbp`` (via ``load_items(<jsonl>)``). A "cut point" is a character
position that falls strictly INSIDE a BPE token of the source text: committing those bytes into
the prompt forces an off-distribution re-tokenization for a token-level model (the PBP), while a
byte model is unaffected.

Mechanism (tokenizer-agnostic, uses only ``get_token_offsets``):
  * Tokenize the text; ``get_token_offsets`` returns each token's start CHARACTER offset (it snaps
    to UTF-8 char boundaries, so multi-byte scripts are safe).
  * For a token spanning chars [a, b) with (b - a) > commit_chars, set
        prefix   = text[:a]                  # a is a natural token boundary (clean/aligned cut)
        boundary = text[a : a+commit_chars]  # committing this lands the cut INSIDE the token
        word     = text[a+commit_chars : e]  # e snapped to a later token boundary
  * commit_chars=1 reproduces the canonical cases automatically: English token " milk" -> commit
    the space (the "don't end your prompt with a space" PBP); Chinese token 北京 -> commit 北.

The downstream decomposition in run_pbp scores P(word | prefix) - P(boundary | prefix) (aligned)
vs P(word | prefix+boundary) (misaligned); byte models give delta_bpc == 0 by construction.

Usage:
  python -m apps.aunet.data.pbp_gen --tokenizer tokenizer/llama3/tokenizer.model \
      --data data/dclm_baseline_1.0_2shards_shuffled --stratum en_space \
      --max-items 2000 --out runs/pbp_items.jsonl
  # Chinese / code strata: point --data at FLORES-zh / a code corpus and set --stratum.
Append multiple strata to the same --out (the eval aggregates per stratum).
"""
import argparse
import glob
import json
import os
import random
import sys
from typing import Dict, Iterable, List, Optional


def generate_cut_items(
    texts: Iterable[str],
    tokenizer,
    stratum: str,
    commit_chars: int = 1,
    window_chars: int = 24,
    min_word_chars: int = 4,
    min_prefix_chars: int = 24,
    max_prefix_chars: int = 512,
    per_doc: int = 6,
    max_items: int = 2000,
    seed: int = 0,
    boundary_must_extend_token: bool = True,
) -> List[Dict[str, str]]:
    """Build mid-token-cut PBP items from `texts`. `tokenizer` needs `get_token_offsets(text)
    -> (substrs, char_offsets)`. Returns a deduped, shuffled list capped at `max_items`."""
    rng = random.Random(seed)
    items: List[Dict[str, str]] = []
    seen = set()

    for text in texts:
        if len(items) >= max_items:
            break
        if not text or len(text) < min_prefix_chars + window_chars:
            continue
        try:
            _, offsets = tokenizer.get_token_offsets(text)
        except Exception:
            continue
        if len(offsets) < 3:
            continue
        bounds = offsets + [len(text)]  # token i spans chars [bounds[i], bounds[i+1])
        bset = set(bounds)

        # Candidate tokens: multi-char (room to cut), with enough leading context.
        cands = [i for i in range(len(offsets))
                 if bounds[i + 1] - bounds[i] > commit_chars
                 and min_prefix_chars <= bounds[i] <= max_prefix_chars]
        rng.shuffle(cands)

        n_doc = 0
        for i in cands:
            if n_doc >= per_doc or len(items) >= max_items:
                break
            a = bounds[i]
            c = a + commit_chars
            # word ends at the first token boundary >= c+min_word_chars, capped by window.
            hi = c + window_chars
            ends = [o for o in bounds if c + min_word_chars <= o <= hi]
            e = min(ends) if ends else min(len(text), hi)
            prefix, boundary, word = text[:a], text[a:c], text[c:e]
            if not boundary or not word.strip() or len(word.encode("utf-8")) < 2:
                continue
            if "\n" in boundary:                      # keep the committed unit clean
                continue
            if boundary_must_extend_token and c in bset:
                continue                              # c must be strictly inside token i (mid-token)
            key = (prefix, boundary, word)
            if key in seen:
                continue
            seen.add(key)
            items.append({"stratum": stratum, "prefix": prefix, "boundary": boundary, "word": word})
            n_doc += 1

    rng.shuffle(items)
    return items[:max_items]


def _iter_texts(data: str, text_keys, max_bytes: int) -> Iterable[str]:
    """Yield document strings from a jsonl dir/file (any of text_keys) or a plain .txt file."""
    if os.path.isdir(data):
        files = sorted(glob.glob(os.path.join(data, "*.jsonl")))
    else:
        files = [data]
    seen = 0
    for fp in files:
        if seen >= max_bytes:
            break
        is_jsonl = fp.endswith(".jsonl") or fp.endswith(".json")
        with open(fp, "r") as f:
            if is_jsonl:
                for line in f:
                    if seen >= max_bytes:
                        break
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    txt = next((obj[k] for k in text_keys if isinstance(obj.get(k), str)), None)
                    if txt:
                        seen += len(txt.encode("utf-8", errors="ignore"))
                        yield txt
            else:
                txt = f.read()
                seen += len(txt.encode("utf-8", errors="ignore"))
                yield txt


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tokenizer", required=True, help="llama3 tiktoken tokenizer.model (BPE victim)")
    ap.add_argument("--data", required=True, help="dir of *.jsonl, a single .jsonl, or a .txt file")
    ap.add_argument("--stratum", required=True, help="label, e.g. en_space / code_space / zh_char")
    ap.add_argument("--out", required=True, help="JSONL to APPEND items to")
    ap.add_argument("--text-key", default="text,content", help="comma list of jsonl keys to try")
    ap.add_argument("--commit-chars", type=int, default=1, help="chars committed into the prompt (mid-token depth)")
    ap.add_argument("--window-chars", type=int, default=24)
    ap.add_argument("--min-word-chars", type=int, default=4)
    ap.add_argument("--min-prefix-chars", type=int, default=24)
    ap.add_argument("--max-prefix-chars", type=int, default=512)
    ap.add_argument("--per-doc", type=int, default=6)
    ap.add_argument("--max-items", type=int, default=2000)
    ap.add_argument("--max-bytes", type=int, default=30_000_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    sys.path.insert(0, os.getcwd())
    from lingua.tokenizer import TikTokenTokenizer

    tok = TikTokenTokenizer(args.tokenizer)
    text_keys = [k.strip() for k in args.text_key.split(",") if k.strip()]
    texts = _iter_texts(args.data, text_keys, args.max_bytes)
    items = generate_cut_items(
        texts, tok, args.stratum,
        commit_chars=args.commit_chars, window_chars=args.window_chars,
        min_word_chars=args.min_word_chars, min_prefix_chars=args.min_prefix_chars,
        max_prefix_chars=args.max_prefix_chars, per_doc=args.per_doc,
        max_items=args.max_items, seed=args.seed,
    )
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "a") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"wrote {len(items)} '{args.stratum}' items -> {args.out} "
          f"(commit_chars={args.commit_chars}, window={args.window_chars})")


if __name__ == "__main__":
    main()
