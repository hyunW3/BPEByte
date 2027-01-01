"""Shared primitives for ALL generation-framed MC task families.

Every per-family utils module imports `make_mcq` from here (via the sys.path snippet
below) so the deterministic per-doc choice SHUFFLE is byte-for-byte identical across
families and across models (AUNet / BPEByte / Llama) — keeping the selection-bias
mitigation reproducible and comparisons apples-to-apples.

To import from a sibling per-family utils module (lm-eval loads !function files by path,
not on sys.path), use:

    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from gen_mc_helpers import make_mcq, hs_preprocess, LETTERS
"""

import hashlib
import random
import re

LETTERS = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]


def _seed_from(text: str) -> int:
    # Stable 64-bit seed from the doc stem -> same shuffle every run, every model, every family.
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)


def _shuffle(choices, gold_idx, seed_text):
    order = list(range(len(choices)))
    random.Random(_seed_from(seed_text)).shuffle(order)
    shuffled = [choices[i] for i in order]
    return shuffled, order.index(gold_idx)


def make_mcq(stem, choices, gold_idx, seed_text, question=None, shuffle=True):
    """Render a lettered MCQ prompt + gold letter, optionally shuffling choices.

    stem      : context shown before the options (already preprocessed)
    question  : optional instruction line placed between stem and options
    returns   : {q_text: full prompt ending 'Answer:', q_answer: gold letter, gold: idx}
    """
    choices = [str(c) for c in choices]
    if shuffle:
        choices, gold_idx = _shuffle(choices, gold_idx, seed_text)
    lines = [stem]
    if question:
        lines.append(question)
    lines += [f"{LETTERS[i]}. {c}" for i, c in enumerate(choices)]
    lines.append("Answer:")
    return {
        "q_text": "\n".join(lines),
        "q_answer": LETTERS[gold_idx],
        "gold": gold_idx,
        # Bare answer letters for the letter-LIKELIHOOD variant (output_type:multiple_choice):
        # score P(letter | q_text) and argmax, instead of GENERATING the letter. Uses the
        # loglikelihood path (works for BPEByte, whose bt greedy generation degenerates).
        "letters": [LETTERS[i] for i in range(len(choices))],
    }


def hs_preprocess(text):
    """HellaSwag/wikihow bracket cleanup (shared by hellaswag + its noise variants)."""
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    text = text.replace("  ", " ")
    return text
