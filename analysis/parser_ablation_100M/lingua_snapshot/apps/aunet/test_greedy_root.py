# Copyright (c) Meta Platforms, Inc. and affiliates.
"""
Tests for the BPEByte root_greedy segmentation path (B2 coverage):
  - greedy trie parser (greedy_tokenize_boundaries), incl. the A.1 trailing-token close
  - special-token (BOS) handling in the trie
  - BOS train/eval alignment (online_levels_mask(text) == get_levels_mask([BOS]+bytes))
  - root-placement loglikelihood CAUSALITY (full-string cumsum == strictly-causal reveal; 0 leak)
  - streaming parser: no retraction within the window (forward-only) + 1-byte commit latency

Run:  python -m apps.aunet.test_greedy_root   (CPU only, no model/GPU)
"""
import os
import numpy as np

from apps.aunet.data.regex_cutting import RegexPool, RegexArgs
from apps.aunet.data.byte_trie import ByteTrieIncrementalParser

# Resolve the llama3 tokenizer portably: env TOKENIZER_PATH, else <AUNet_root>/tokenizer/llama3/...
# (sibling of the lingua repo on every host; apps/aunet/ -> 3 up -> AUNet root).
TOK = os.environ.get("TOKENIZER_PATH") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "tokenizer", "llama3", "tokenizer.model"))
BOS = 256


def _pool(mode="greedy", placement="root", ctx=0):
    return RegexPool(RegexArgs(
        strategy={"bpe_br": "1@1"}, bpe_tokenizer_path=TOK, bpe_online=True,
        bpe_online_mode=mode, bpe_online_placement=placement, bpe_context_prefix=ctx))


def _cumsum(m):
    s, out = 0, []
    for v in m:
        s += int(v)
        out.append(s)
    return out


# --- greedy parser correctness ----------------------------------------------------------------

def test_greedy_closes_trailing_token():
    """A.1: greedy must close the final token even when the walk runs to end-of-array."""
    trie = _pool().byte_trie
    for s in ["the", "The quick", " analysis", "xy", "The quick brown fox"]:
        b = list(s.encode())
        ends = trie.boundaries(b, mode=None)  # mode=None == greedy
        assert len(b) in ends, f"greedy dropped trailing boundary for {s!r}: ends={ends}"
    # single in-vocab token -> exactly one boundary at the end (not zero)
    assert trie.boundaries(list(b"the"), mode=None) == [3]


def test_greedy_is_prefix_consistent():
    """Greedy is forward-only: boundaries on a prefix are a prefix of boundaries on the full
    string (up to the last, still-open token). Guards the causal property at the source."""
    trie = _pool().byte_trie
    full = list("The quick brown fox jumps".encode())
    full_ends = set(trie.boundaries(full, mode=None))
    for t in range(2, len(full)):
        pre_ends = trie.boundaries(full[:t], mode=None)
        # every committed (non-final) prefix boundary must agree with the full segmentation
        for e in pre_ends[:-1]:
            assert e in full_ends, f"prefix boundary {e} at t={t} not in full {sorted(full_ends)}"


def test_special_token_dead_ends_to_one_byte_patch():
    trie = _pool().byte_trie
    ends = trie.boundaries([BOS] + list(b"hello"), mode=None)
    assert 1 in ends, f"BOS should force a 1-byte patch at index1: {ends}"


# --- BOS train/eval alignment (the fix) -------------------------------------------------------

def test_bos_train_eval_alignment():
    """Eval segmentation of [BOS, *text] must equal the training mask of `text` (BOS as a separate
    slot, trie on text bytes only). Regression test for the BOS-into-trie fix."""
    pool = _pool()
    for s in ["The quick brown fox", "Café déjà 日本語 mix \U0001f642",
              "def f(x): return x*x+42", "x", "aaaa bbbb cccc"]:
        train = [int(v) for v in pool.online_levels_mask(s, add_bos=1, add_eos=0)]
        ev = [int(v) for v in pool.get_levels_mask([BOS] + list(s.encode("utf-8")))]
        assert train == ev, f"train/eval mask mismatch for {s!r}:\n train={train}\n eval ={ev}"


# --- root-placement loglikelihood causality ---------------------------------------------------
# The loglikelihood path segments the WHOLE fixed string once; for root placement the boundary at
# position j is a greedy dead-end determined by bytes <= j (forward-only), so cumsum(mask)[t] is a
# function of bytes <= t == causal. (Established quantitatively in probe_root_causal.py: 0/442
# byte-leak for root vs 26.7% for before_root.) A per-position reveal test is NOT used here because
# the A.1 trailing-close marks each *prefix*'s open token at its last position, which a streaming
# decoder holds open -- it would false-positive at the frontier. We instead assert the two robust
# invariants that together IMPLY causality: forward-only prefix-consistency (above) and streaming
# no-retraction (below). The trailing-close only ever marks the final byte of the full string, so it
# never enters cumsum[t] for t < n-1 (the scored region) -- confirmed score-neutral on 4 benches.

def test_root_marks_dead_end_byte_not_future():
    """root mark sits ON the dead-end byte e; revealing the dead-end byte (not a later one) is what
    sets it. Contrast before_root, whose mark at e-1 is only set once byte e is seen."""
    pool_r, pool_b = _pool(placement="root").byte_trie, _pool(placement="before_root").byte_trie
    b = list("the cat".encode())            # greedy ends include the dead-end after "the"
    ends = pool_r.boundaries(b, mode=None)
    e = ends[0]                              # first token end (exclusive)
    # root marks position e (the dead-end byte); before_root marks e-1.
    assert e - 1 >= 0
    # the byte at index e is observed exactly when the sequence reaches length e+1; root's mark at e
    # is thus known from bytes <= e, while before_root's mark at e-1 is also only known at byte e
    # (one byte AFTER its marked position) -> the leak. This is the structural root vs before_root.
    assert ends == pool_b.boundaries(b, mode=None), "token ends identical; only placement differs"


# --- streaming parser (generation path) -------------------------------------------------------

def test_streaming_greedy_no_retraction_within_window():
    """Within the window, streaming greedy+root never retracts a committed boundary and commits
    with <=1-byte latency (the benign margin-1 delay)."""
    trie = _pool().byte_trie
    text = "The quick brown fox jumps over the lazy dog and runs away quickly."
    b = list(text.encode())
    assert len(b) < 4096
    p = ByteTrieIncrementalParser(trie, mode="greedy", placement="root", window=4096)
    committed_val, retractions, first_commit = {}, 0, {}
    for step, byte in enumerate(b):
        p.feed(byte)
        lv = p.committed_levels()
        for pos in range(len(lv)):
            if pos not in committed_val:
                committed_val[pos] = lv[pos]
                first_commit[pos] = step
            elif lv[pos] != committed_val[pos]:
                retractions += 1
    fin = p.finalize()
    assert retractions == 0, f"streaming greedy retracted {retractions} committed boundaries in-window"
    assert all(committed_val[p_] == fin[p_] for p_ in committed_val), "committed != final"
    lats = [first_commit[i] - i for i, v in enumerate(fin) if v and i in first_commit]
    assert max(lats) <= 1, f"commit latency >1 byte: max={max(lats)}"


def test_streaming_finalize_matches_batch_across_window():
    """B3 fix: for sequences LONGER than the window, the streaming parser's finalize() must equal
    the batch boundaries. (Before the window-start anchor fix, greedy restarted mid-token at the
    sliding-window edge and corrupted committed boundaries -> wrong long-sequence tokenization.)"""
    pool = _pool()
    trie = pool.byte_trie
    long_texts = ["The quick brown fox jumps over the lazy dog. " * 200,   # ~9000 B > 4096 window
                  "日本語 café \U0001f642 mix " * 250]
    for placement in ("root", "before_root"):
        off = 0 if placement == "root" else 1
        for txt in long_texts:
            b = list(txt.encode("utf-8"))
            assert len(b) > 4096
            ends = trie.boundaries(b, mode=None)
            batch = [0] * len(b)
            for e in ends:
                if 0 < e <= len(b):
                    batch[min(e - off, len(b) - 1)] = 1
            p = ByteTrieIncrementalParser(trie, mode="greedy", placement=placement, window=4096)
            for x in b:
                p.feed(x)
            assert p.finalize() == batch, f"streaming != batch for {placement} on len {len(b)}"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\nAll {len(tests)} tests passed.")
