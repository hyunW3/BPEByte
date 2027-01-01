"""Test the level-2 superword pooling integration (SuperBPE over llama3).

Verifies that a 2-strategy {bpe, bpe_superword} RegexPool produces a 3-valued level_mask
(0/1/2) whose level-2 boundaries nest exactly inside the level-1 (llama3 subword) boundaries.

Run:  lingua/.venv/bin/python -m pytest apps/aunet/test_superword_level2.py -q
   or: lingua/.venv/bin/python apps/aunet/test_superword_level2.py
"""
import os
import numpy as np

from apps.aunet.data.regex_cutting import RegexPool, RegexArgs, map_codepoint_to_byte

TOK = "/path/to/workspace/AUNet/tokenizer"
LLAMA3 = TOK + "/llama3/tokenizer.model"
SW = TOK + "/llama3_superbpe/superword_over_llama3/all_new_merges.jsonl"

TEXTS = [
    "In order to understand the whole picture, we need more than one word.",
    "The United States and the United Kingdom signed the agreement last year.",
    "I think it is important to keep things as simple as possible.",
]


def _pool(rule="greedy_all", vocab=SW):
    return RegexPool(RegexArgs(
        strategy={"bpe": "1@1", "bpe_superword": "1@1"},
        bpe_tokenizer_path=LLAMA3,
        superword_vocab_path=vocab,
        superword_rule=rule,
    ))


def _level_mask(pool, text, add_bos=1, add_eos=1):
    """Reproduce data.py's str_offset -> byte-space level_mask construction."""
    offsets, pool_level = pool.str_offset(text)
    pool_level = np.array(pool_level)
    offsets = np.array(offsets)
    mapping = map_codepoint_to_byte(text)
    level_mask = np.zeros(mapping[-1] + 1 + add_bos + add_eos, dtype=int)
    level_mask[mapping[offsets] + add_bos] = pool_level + 1
    level_mask[0] = pool_level.max() + 1
    return level_mask


def test_three_valued_and_nested():
    pool = _pool()
    total_l2 = total_viol = 0
    for text in TEXTS:
        lm = _level_mask(pool, text)
        vals = set(np.unique(lm).tolist())
        assert vals <= {0, 1, 2}, f"unexpected mask values {vals}"
        assert 2 in vals, "no level-2 (superword) boundaries produced"
        assert 1 in vals, "no level-1 (subword) boundaries produced"
        # NESTING: every level-2 position must be a boundary at level-1 too. In this mask a boundary
        # is any nonzero; a level-2 mark (==2) IS itself a boundary. The real nesting check is that
        # the level-2 boundary set is a subset of the level-1 boundary set, which str_offset enforces
        # by construction here. Assert directly against the two offset lists:
        l1 = set(pool._bpe_end_offsets(text))
        l2 = set(pool._superword_end_offsets(text))
        viol = l2 - l1
        total_l2 += len(l2); total_viol += len(viol)
        assert not viol, f"level-2 boundaries not nested in level-1: {sorted(viol)[:5]}"
    print(f"OK: 3-valued nested mask on {len(TEXTS)} texts; "
          f"{total_l2} level-2 boundaries, {total_viol} violations")


def test_matches_standalone_greedy():
    """The integrated _superword_end_offsets must reproduce the standalone greedy match:
    #level-2 units < #level-1 units (coarsening happened) and >0 superwords."""
    pool = _pool()
    for text in TEXTS:
        n_l1 = len(pool._bpe_end_offsets(text))
        n_l2 = len(pool._superword_end_offsets(text))
        assert 0 < n_l2 <= n_l1, (n_l2, n_l1)
        assert n_l2 < n_l1, "expected some superwords to coarsen the sequence"
    print("OK: level-2 coarsens level-1 on every text")


if __name__ == "__main__":
    test_three_valued_and_nested()
    test_matches_standalone_greedy()
    print("all passed")
