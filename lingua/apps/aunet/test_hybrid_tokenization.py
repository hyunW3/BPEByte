# Copyright (c) Meta Platforms, Inc. and affiliates.
"""
Tests for the HYBRID prefill/decode tokenization path (PoC/hybrid_prefill_decode_tokenization_en.md):
  - disjoint partition: prefill [0,P) + decode [P,n), no byte dropped/duplicated (region_mask)
  - decode region is EXACTLY root_greedy on byte[P:] (leak-free at the split)
  - equivalence edges: P=0 == pure greedy (C_online); P=n == prefill-only
  - determinism: content-hash boundary is stable across calls (train/eval agree, resume exact)
  - boundary sampler ranges (B1/B2/B3) + UTF-8 multibyte text

Run:  python -m apps.aunet.test_hybrid_tokenization   (CPU only, no model/GPU)
"""
import os
import numpy as np

from apps.aunet.data.regex_cutting import RegexPool, RegexArgs

TOK = os.environ.get("TOKENIZER_PATH") or os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "tokenizer", "llama3", "tokenizer.model"))

TEXTS = [
    "The quick brown fox jumps over the lazy dog.",
    "Tokenization consistency between training and inference is the whole game.",
    "café — naïve façade — 日本語のテキスト — 🚀 emoji bytes",
    "a",
    "aa bb cc dd ee ff gg hh ii jj kk ll mm nn oo pp",
]


def _hybrid_pool(prefill="offline_leaf", boundary="uniform_full", seed=0):
    return RegexPool(RegexArgs(
        strategy={"bpe_br": "1@1"}, bpe_tokenizer_path=TOK, bpe_online=True,
        bpe_online_mode="greedy", bpe_online_placement="root",
        bpe_hybrid=True, bpe_hybrid_prefill=prefill, bpe_hybrid_boundary=boundary, bpe_hybrid_seed=seed))


def _greedy_pool():
    return RegexPool(RegexArgs(
        strategy={"bpe_br": "1@1"}, bpe_tokenizer_path=TOK, bpe_online=True,
        bpe_online_mode="greedy", bpe_online_placement="root"))


# --- disjoint partition + region_mask ---------------------------------------------------------

def _snap_of(rm, n):
    """Recover the decode-start byte (snap) from region_mask (add_bos=0): first index set to 1."""
    nz = np.nonzero(rm)[0]
    return int(nz[0]) if len(nz) else n


def test_partition_no_dup_no_drop():
    """region_mask is 0 on prefill [0,snap) and 1 on decode [snap,n); every byte covered once."""
    for prefill in ("offline_leaf", "bt"):
        pool = _hybrid_pool(prefill=prefill)
        for text in TEXTS:
            n = len(text.encode())
            lm, rm = pool.hybrid_levels_mask(text, add_bos=0, add_eos=0)
            assert len(lm) == n and len(rm) == n, f"length mismatch {prefill} {text!r}"
            snap = _snap_of(rm, n)
            assert rm[:snap].sum() == 0, f"prefill region leaked a decode label ({prefill}, snap={snap})"
            assert rm[snap:].sum() == (n - snap), f"decode region under-labeled ({prefill}, snap={snap})"
            assert int(rm.sum()) == n - snap


def test_decode_region_is_pure_greedy():
    """The decode-region boundaries in the hybrid mask equal root_greedy run on byte[snap:] alone
    (the leak-free property the PoC measures: decode cannot see/merge prefill bytes)."""
    for prefill in ("offline_leaf", "bt"):
        pool = _hybrid_pool(prefill=prefill)
        for text in TEXTS:
            b = list(text.encode())
            n = len(b)
            lm, rm = pool.hybrid_levels_mask(text, add_bos=0, add_eos=0)
            snap = _snap_of(rm, n)
            decode_bounds = sorted(i - snap for i in range(snap, n) if lm[i] == 1)
            # dedup: root placement can clamp the final token's boundary onto n-1 (a duplicate), which
            # hybrid_levels_mask collapses via its `bounds` set — mirror that here.
            greedy_suffix = sorted({e for e in pool.online_byte_boundaries(b[snap:], mode="greedy") if 0 <= e < n - snap})
            assert decode_bounds == greedy_suffix, f"decode != pure greedy for {text!r} ({prefill}, snap={snap})"


def test_backward_snap():
    """Spec §3.2: snap<=b, prefill tokens are WHOLE (region closed at snap-1), and the tail bytes
    [snap, b) of a straddling prefill token fall into the DECODE region."""
    for prefill in ("offline_leaf", "bt"):
        pool = _hybrid_pool(prefill=prefill, boundary="uniform_full")
        for text in TEXTS:
            n = len(text.encode())
            b = pool._hybrid_sample_boundary(n, text)
            lm, rm = pool.hybrid_levels_mask(text, add_bos=0, add_eos=0)
            snap = _snap_of(rm, n)
            assert snap <= b, f"snap {snap} not backward of b {b} ({prefill}, {text!r})"
            if 0 < snap < n:
                assert lm[snap - 1] == 1, f"prefill not closed at a whole-token boundary snap-1={snap-1}"
            # tail bytes [snap, b) belong to the decode region
            assert all(rm[i] == 1 for i in range(snap, min(b, n))), "straddle tail not in decode region"


# --- equivalence edges (monkeypatch the boundary) ---------------------------------------------

def test_P0_equals_pure_greedy():
    """P=0 (all-decode) must reproduce C_online exactly: hybrid level_mask == greedy online mask."""
    pool = _hybrid_pool()
    pool._hybrid_sample_boundary = lambda n, text: 0
    ref = _greedy_pool()
    for text in TEXTS:
        lm, rm = pool.hybrid_levels_mask(text, add_bos=1, add_eos=0)
        ref_lm = ref.online_levels_mask(text, add_bos=1, add_eos=0)
        assert np.array_equal(lm, ref_lm), f"P=0 hybrid != C_online greedy for {text!r}"
        assert int(rm.sum()) == len(text.encode()), "P=0 should mark the whole seq as decode"


def test_Pn_is_prefill_only():
    """P=n (all-prefill): decode region empty, region_mask all-zero, prefill patch closed at n-1."""
    pool = _hybrid_pool()
    pool._hybrid_sample_boundary = lambda n, text: n
    for text in TEXTS:
        n = len(text.encode())
        lm, rm = pool.hybrid_levels_mask(text, add_bos=0, add_eos=0)
        assert int(rm.sum()) == 0, "all-prefill should have no decode bytes"
        assert lm[n - 1] == 1, "prefill patch must be closed at the boundary n-1"


# --- determinism + sampler ranges -------------------------------------------------------------

def test_boundary_is_deterministic():
    """Same text -> same P and same masks across calls (train/eval agreement + resume safety)."""
    pool = _hybrid_pool(boundary="uniform_full")
    for text in TEXTS:
        n = len(text.encode())
        p1 = pool._hybrid_sample_boundary(n, text)
        p2 = pool._hybrid_sample_boundary(n, text)
        assert p1 == p2
        lm1, rm1 = pool.hybrid_levels_mask(text)
        lm2, rm2 = pool.hybrid_levels_mask(text)
        assert np.array_equal(lm1, lm2) and np.array_equal(rm1, rm2)


def test_sampler_ranges():
    """B1 in [0,n]; B2 == n//2; B3 in [n//3, 2n//3]."""
    for text in TEXTS:
        n = len(text.encode())
        assert 0 <= _hybrid_pool(boundary="uniform_full")._hybrid_sample_boundary(n, text) <= n
        assert _hybrid_pool(boundary="static_half")._hybrid_sample_boundary(n, text) == n // 2
        mid = _hybrid_pool(boundary="uniform_mid")._hybrid_sample_boundary(n, text)
        assert n // 3 <= mid <= (2 * n) // 3 or n < 3


def test_seed_changes_boundary():
    """Different bpe_hybrid_seed shifts the sampled boundary (so seed replicates differ)."""
    text = TEXTS[1]
    n = len(text.encode())
    ps = {_hybrid_pool(seed=s)._hybrid_sample_boundary(n, text) for s in range(8)}
    assert len(ps) > 1, "seed should vary the boundary across replicates"


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"  ok  {fn.__name__}")
    print(f"\nALL {len(fns)} HYBRID TESTS PASSED")
