"""Tests for entropy patching (apps/aunet/data/entropy_patch.py).

Covers the torch-free core: the boundary rules, threshold calibration, and the streaming parser's
per-byte decision (its committed levels must equal the batch rule on the same entropies). The
torch-backed EntropyModel is exercised only when a real checkpoint is provided via ENTROPY_CKPT.

Run: cd lingua && python -m apps.aunet.test_entropy_patch
"""
import os

import numpy as np

from apps.aunet.data.entropy_patch import (
    entropy_patch_starts, bytes_per_patch, calibrate_theta,
    EntropyPatcher, EntropyIncrementalParser,
)


def test_global_rule():
    H = [0.0, 5.0, 1.0, 9.0, 0.5]
    # t in [1,n): H[t] > 3.0 -> t=1 (5.0), t=3 (9.0)
    assert entropy_patch_starts(H, "global", 3.0) == [1, 3]
    assert entropy_patch_starts(H, "global", 100.0) == []
    assert entropy_patch_starts([], "global", 0.0) == []
    assert entropy_patch_starts([1.0], "global", 0.0) == []  # index 0 excluded (forced separately)
    print("ok test_global_rule")


def test_monotonic_rule():
    H = [1.0, 1.5, 4.0, 3.9, 8.0]
    # dH = [+0.5, +2.5, -0.1, +4.1] at t=1..4; > 1.0 -> t=2, t=4
    assert entropy_patch_starts(H, "monotonic", 1.0) == [2, 4]
    print("ok test_monotonic_rule")


def test_bytes_per_patch():
    assert bytes_per_patch(10, 0) == 10.0   # one patch
    assert bytes_per_patch(10, 1) == 5.0    # two patches
    assert bytes_per_patch(0, 5) == 0.0
    print("ok test_bytes_per_patch")


def test_calibrate_theta_hits_target():
    rng = np.random.default_rng(0)
    # 20 sequences of 200 bytes, entropies ~ U[0,10]
    ent = [rng.uniform(0, 10, size=200) for _ in range(20)]
    for rule in ("global", "monotonic"):  # both rules (monotonic was untested -- review #6/#9)
        target = 4.5
        theta = calibrate_theta(ent, rule, target)
        total = sum(len(e) for e in ent)
        starts = sum(len(entropy_patch_starts(e, rule, theta)) for e in ent)
        achieved = bytes_per_patch(total, starts)
        assert abs(achieved - target) < 0.3, (rule, achieved, theta)
        print(f"ok test_calibrate_theta_hits_target [{rule}] (theta={theta:.3f}, bps={achieved:.3f})")


def test_calibrate_theta_step_plateau():
    # All rule values identical -> bytes/patch is a single step; calibration must not stall mid-plateau
    # but land on an achievable point (review #9).
    ent = [np.array([0.0] + [5.0] * 99) for _ in range(5)]  # global: 99 values all == 5.0
    theta = calibrate_theta(ent, "global", 4.5)
    # theta just below 5 -> all fire (bps~1); just above -> none fire (bps=100). closest to 4.5 is "none".
    starts = sum(len(entropy_patch_starts(e, "global", theta)) for e in ent)
    assert starts in (0, 5 * 99), starts  # one of the two achievable extremes, not a crash
    print(f"ok test_calibrate_theta_step_plateau (theta={theta:.3f}, starts={starts})")


class _FakeModel:
    """Replays a scripted H(x_t) sequence; entropy_next is called once per fed byte (in order)."""
    def __init__(self, entropies):
        self._seq = list(entropies)
        self._i = 0
        self._win = 10_000  # unbounded window for the scripted test

    def entropy_next(self, _context):
        h = self._seq[self._i]
        self._i += 1
        return h


def _scripted_parser(entropies, rule, theta, newline_reset=False):
    patcher = EntropyPatcher.__new__(EntropyPatcher)  # bypass __init__ (no model load)
    patcher.rule, patcher.theta, patcher.newline_reset = rule, theta, newline_reset
    patcher._model = _FakeModel(entropies)
    return EntropyIncrementalParser(patcher)


def test_streaming_matches_batch():
    for rule, theta in [("global", 3.0), ("monotonic", 1.0)]:
        H = [0.0, 5.0, 1.0, 9.0, 0.5, 6.0, 6.0, 2.0]
        parser = _scripted_parser(H, rule, theta)
        for t in range(len(H)):
            parser.feed(ord("a"))
        levels = parser.committed_levels()
        # batch rule -> expected internal starts; index 0 forced to 1 by the parser too
        starts = set(entropy_patch_starts(H, rule, theta))
        expected = [1 if (t == 0 or t in starts) else 0 for t in range(len(H))]
        assert levels == expected, (rule, levels, expected)
        assert parser.pos_at_root == len(H)  # margin 0: all committed
        print(f"ok test_streaming_matches_batch [{rule}] levels={levels}")


def test_streaming_newline_reset():
    # monotonic rule: a '\n' resets _prev_H, so the FIRST byte of the next segment cannot open a
    # boundary by a cross-newline entropy jump (review #2). Bytes: a b \n c  with rising entropy.
    H = [1.0, 2.0, 3.0, 9.0]            # dH = +1,+1,+6; theta=0.5 would fire at t=1,2,3 w/o reset
    nl = ord("\n")
    parser = _scripted_parser(H, "monotonic", 0.5, newline_reset=True)
    for b in [ord("a"), ord("b"), nl, ord("c")]:
        parser.feed(b)
    levels = parser.committed_levels()
    # t=0 forced; t=1 (dH=1>0.5) boundary; t=2 is '\n' (dH=1>0.5) boundary then RESET; t=3 'c' is the
    # first byte of the new segment -> _prev_H=None -> NO boundary despite dH=6.
    assert levels == [1, 1, 1, 0], levels
    print(f"ok test_streaming_newline_reset levels={levels}")


def test_streaming_snapshot_restore():
    H = [0.0, 5.0, 1.0, 9.0]
    parser = _scripted_parser(H, "global", 3.0)
    parser.feed(1); parser.feed(2)
    snap = parser.snapshot()
    parser.feed(3); parser.feed(4)
    assert len(parser.committed_levels()) == 4
    parser.restore(snap)
    assert len(parser.committed_levels()) == 2
    assert parser.buf == [1, 2]
    print("ok test_streaming_snapshot_restore")


def test_entropy_gpu_eval_vs_train_paths():
    """entropy_gpu is a TRAINING-only optimization: online_levels_mask (train) returns a placeholder
    that train.py overrides on GPU, but _online_levels_mask_bytes (eval/loglikelihood/generation) must
    still compute REAL boundaries -- a placeholder there returns an all-zero mask = one giant patch =
    broken eval. Regression guard for that bug."""
    from apps.aunet.data.regex_cutting import RegexArgs, RegexPool

    class _FakePatcher:  # deterministic stand-in for the byte-LM, so the test needs no real model
        rule, theta, newline_reset = "global", 3.0, False
        def boundary_positions(self, bs):
            return [t for t in range(1, len(bs)) if bs[t] % 2 == 1]

    bs = list(b"abcdef")  # odd bytes a,c,e -> internal starts at 2,4
    real_eval = [0, 0, 1, 0, 1, 0]
    for gpu in (False, True):
        args = RegexArgs(strategy={"bpe_br": "1@1"}, bpe_online=True, bpe_online_mode="entropy",
                         bpe_online_placement="root", entropy_model_path="/x", entropy_rule="global",
                         entropy_theta=3.0, entropy_gpu=gpu)
        pool = RegexPool(args)
        # The eval path has TWO entropy branches: entropy_gpu=False uses self.entropy_patcher
        # (-> _entropy_patcher), entropy_gpu=True uses self._entropy_gpu_boundary_positions (a SEPARATE
        # lazy GPU-model loader). Stub BOTH with the fake so the test stays model-free and asserts the
        # plumbing (BOS peel + shift; entropy_gpu must NOT short-circuit eval to an all-zero mask).
        pool._entropy_patcher = _FakePatcher()
        pool._entropy_gpu_boundary_positions = _FakePatcher().boundary_positions
        # EVAL path always real, regardless of entropy_gpu (the bug was an all-zero return when gpu)
        assert pool._online_levels_mask_bytes(bs) == real_eval, (gpu, pool._online_levels_mask_bytes(bs))
        # BOS peeled + real boundaries shifted
        assert pool._online_levels_mask_bytes([256] + bs) == [1] + real_eval
        train = [int(v) for v in pool.online_levels_mask("abcdef")]
        if gpu:
            assert train == [1, 0, 0, 0, 0, 0], train          # placeholder (overridden in train.py)
        else:
            assert train == [1, 0, 1, 0, 1, 0], train          # real boundaries (BOS forced + 2,4)
    print("ok test_entropy_gpu_eval_vs_train_paths")


def test_entropy_model_optional():
    """Gated real-model test of the load-bearing claims (review #6): causality, and that the streaming
    parser reproduces the batch boundaries on the MODEL's own entropies — including a newline and a
    sequence longer than the model's max_seqlen (exercises chunking + newline reset)."""
    ckpt = os.environ.get("ENTROPY_CKPT")
    if not ckpt:
        print("skip test_entropy_model_optional (set ENTROPY_CKPT=<consolidated dir> to run)")
        return
    from apps.aunet.data.entropy_patch import EntropyModel

    for device in (["cpu"] + (["cuda"] if os.environ.get("ENTROPY_TEST_CUDA") else [])):
        m = EntropyModel(ckpt, device=device)
        s = list(b"Hello world, this is a test.\nSecond line of the document here.")
        H = m.entropies(s)
        assert H.ndim == 1 and len(H) == len(s) and np.all(H >= 0)

        # (a) causality: scoring a prefix gives the same entropies as the prefix of the full scoring
        k = 20
        Hk = m.entropies(s[:k])
        assert np.allclose(H[:k], Hk, atol=1e-4), np.abs(H[:k] - Hk).max()

        # (b) streaming == batch on the model's own entropies, for both rules, incl. newline reset and
        # a >max_seqlen sequence (chunked batch path).
        long_s = s * max(1, (m.max_seqlen // len(s)) + 2)  # exceed max_seqlen -> chunking kicks in
        for nl_reset in (False, True):
            for rule, theta in (("global", float(np.median(m.entropies(long_s)))),
                                ("monotonic", 0.5)):
                patcher = EntropyPatcher.__new__(EntropyPatcher)
                patcher.rule, patcher.theta, patcher.newline_reset = rule, theta, nl_reset
                patcher._model = m
                batch_H = m.entropies(long_s, newline_reset=nl_reset)
                batch_starts = set(entropy_patch_starts(batch_H, rule, theta))
                expected = [1 if (t == 0 or t in batch_starts) else 0 for t in range(len(long_s))]
                parser = EntropyIncrementalParser(patcher)
                for b in long_s:
                    parser.feed(b)
                got = parser.committed_levels()
                mism = [(i, got[i], expected[i]) for i in range(len(expected)) if got[i] != expected[i]]
                assert not mism, f"[{device} {rule} nl={nl_reset}] {len(mism)} mismatches e.g. {mism[:3]}"
        print(f"ok test_entropy_model_optional [{device}] (mean H={H.mean():.3f} nats, "
              f"len={len(long_s)}, max_seqlen={m.max_seqlen})")


if __name__ == "__main__":
    test_global_rule()
    test_monotonic_rule()
    test_bytes_per_patch()
    test_calibrate_theta_hits_target()
    test_calibrate_theta_step_plateau()
    test_streaming_matches_batch()
    test_streaming_newline_reset()
    test_streaming_snapshot_restore()
    test_entropy_gpu_eval_vs_train_paths()
    test_entropy_model_optional()
    print("\nALL ENTROPY-PATCH TESTS PASSED")
