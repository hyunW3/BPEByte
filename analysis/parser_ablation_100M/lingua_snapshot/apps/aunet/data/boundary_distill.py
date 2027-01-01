"""V5/V6 ablation boundary selectors (see generation_available_trick_on_offline_BPEByte.md, Phase 3).

V5 "distilled" (S1): a tiny causal k-gram-backoff classifier DISTILLED from offline real-BPE
cut decisions. Boundary at byte i is a pure function of bytes[i-k+1 .. i] (no boundary-history,
no lookahead), so the batch training mask and the streaming generation mask are IDENTICAL by
construction — zero commitment lag, zero rollback, prefix-stable. Quality = imitation accuracy
of the offline-BPE teacher (graceful degradation; consistency is exact).

V6 "prefix_free" (S3): prune the BPE vocab to a frequency-weighted PREFIX-FREE subset (no kept
token is a proper prefix of another kept token). The selector walk cuts the instant a kept token
completes (kept nodes are leaves of the pruned trie -> uniquely decidable, no maximal-munch
lookahead); a dead-end before any kept token commits the walked bytes greedy-style. Zero
revision; commitment lag bounded by the longest kept token.

Artifacts are built once by the CLI below and loaded by RegexPool via
`bpe_distill_path` / `bpe_prefix_free_vocab_path` (apps/aunet/data/regex_cutting.py).

CLI (CPU only, ~minutes):
  python -m apps.aunet.data.boundary_distill \
      --data /path/dclm_shard.jsonl --tokenizer /path/llama3/tokenizer.model \
      --out-dir /path/tokenizer --n-bytes 20000000
"""
import argparse
import json
import logging
from typing import List, Optional

import numpy as np

logger = logging.getLogger()

# FNV-1a 64-bit, vectorized over positions (numpy uint64 wraps mod 2^64).
_FNV_OFFSET = np.uint64(1469598103934665603)
_FNV_PRIME = np.uint64(1099511628211)


def _fnv_hash_windows(arr: np.ndarray, k: int) -> np.ndarray:
    """FNV-1a over each k-byte window ending at positions k-1..n-1. Returns (n-k+1,) uint64."""
    n = len(arr)
    if n < k:
        return np.empty(0, dtype=np.uint64)
    w = np.lib.stride_tricks.sliding_window_view(arr, k)  # (n-k+1, k)
    h = np.full(w.shape[0], _FNV_OFFSET, dtype=np.uint64)
    for j in range(k):
        h = (h ^ w[:, j].astype(np.uint64)) * _FNV_PRIME
    return h


class DistilledBoundaryPredictor:
    """k-gram backoff lookup: longest order whose context hash was seen with enough support
    wins; p >= 0.5 -> boundary. A max-run cap bounds patch length on unseen text. Pure function
    of the byte window -> batch mask == streaming mask."""

    def __init__(self, path: str):
        z = np.load(path)
        self.orders = [int(k) for k in z["orders"]]          # descending
        self.prior = float(z["prior"])
        self.max_run = int(z["max_run"])
        self.tables = {k: (z[f"k{k}_keys"], z[f"k{k}_p"]) for k in self.orders}

    @classmethod
    def from_arrays(cls, out: dict) -> "DistilledBoundaryPredictor":
        """In-memory construction from a _build_distill_out() dict (no file write). Used by the
        scaling probe to evaluate many table sizes without round-tripping through disk."""
        self = cls.__new__(cls)
        self.orders = [int(k) for k in out["orders"]]
        self.prior = float(out["prior"])
        self.max_run = int(out["max_run"])
        self.tables = {k: (out[f"k{k}_keys"], out[f"k{k}_p"]) for k in self.orders}
        return self

    def _decide(self, bytes_arr: np.ndarray) -> np.ndarray:
        """Per-position raw decision (before the max-run cap). (n,) uint8 in {0,1}."""
        n = len(bytes_arr)
        p = np.full(n, self.prior, dtype=np.float32)
        decided = np.zeros(n, dtype=bool)
        for k in self.orders:  # longest first
            if n < k:
                continue
            keys, pq = self.tables[k]
            if len(keys) == 0:
                continue
            h = _fnv_hash_windows(bytes_arr, k)              # decisions for positions k-1..n-1
            idx = np.searchsorted(keys, h)
            idx_c = np.clip(idx, 0, len(keys) - 1)
            hit = keys[idx_c] == h
            pos = np.arange(k - 1, n)
            take = hit & ~decided[pos]
            p[pos[take]] = pq[idx_c[take]].astype(np.float32) / 255.0
            decided[pos[take]] = True
        return (p >= 0.5).astype(np.uint8)

    def deciding_orders(self, byte_seq: List[int]) -> np.ndarray:
        """Per-byte order that DECIDED each position (0 = no k-gram matched -> prior fallback).
        Diagnostic for the scaling probe: the fraction decided by a long order (k>=6) is the
        fidelity signal — more distill data shifts decision mass from the prior / low orders toward
        sharp high-order contexts. Mirrors _decide's longest-first backoff (pre max-run cap)."""
        n = len(byte_seq)
        order_of = np.zeros(n, dtype=np.int64)
        if n == 0:
            return order_of
        arr = np.asarray(byte_seq, dtype=np.int64)
        decided = np.zeros(n, dtype=bool)
        for k in self.orders:  # longest first
            if n < k:
                continue
            keys, _pq = self.tables[k]
            if len(keys) == 0:
                continue
            h = _fnv_hash_windows(arr, k)
            idx_c = np.clip(np.searchsorted(keys, h), 0, len(keys) - 1)
            hit = keys[idx_c] == h
            pos = np.arange(k - 1, n)
            take = hit & ~decided[pos]
            order_of[pos[take]] = k
            decided[pos[take]] = True
        return order_of

    def mask01(self, byte_seq: List[int]) -> List[int]:
        """Per-byte 0/1 before-root boundary mask (boundary = last byte of a patch)."""
        n = len(byte_seq)
        if n == 0:
            return []
        # int64 (not uint8): byte_seq may carry special tokens >=256 (e.g. BOS) at eval time, which
        # overflow uint8 in numpy>=2. Real bytes 0-255 hash identically (FNV casts to uint64); >=256
        # match no trained k-gram key and fall back to the prior.
        raw = self._decide(np.asarray(byte_seq, dtype=np.int64))
        # Max-run cap: deterministic left-to-right, also a pure function of the byte prefix.
        out = [0] * n
        run = 0
        for i in range(n):
            run += 1
            if raw[i] or run >= self.max_run:
                out[i] = 1
                run = 0
        return out

    def boundary_positions(self, byte_seq: List[int]) -> List[int]:
        return [i for i, v in enumerate(self.mask01(byte_seq)) if v]


class DistilledIncrementalParser:
    """Streaming interface (feed/committed_levels/snapshot/restore/finalize/pos_at_root)
    matching ByteTrieIncrementalParser, for GEN_MODE plumbing. The predictor decides each byte
    instantly from its trailing window -> everything is committed, nothing is ever revised."""

    def __init__(self, predictor: DistilledBoundaryPredictor):
        self.pred = predictor
        self.kmax = max(predictor.orders)
        self.buf: List[int] = []
        self.levels: List[int] = []
        self._run = 0

    @property
    def pos_at_root(self) -> int:
        return len(self.levels)

    def feed(self, byte: int) -> int:
        self.buf.append(int(byte))
        tail = np.asarray(self.buf[-self.kmax:], dtype=np.int64)  # >=256 special tokens (see mask01)
        raw = self.pred._decide(tail)[-1]
        self._run += 1
        if raw or self._run >= self.pred.max_run:
            self.levels.append(1)
            self._run = 0
        else:
            self.levels.append(0)
        return len(self.levels)

    def finalize(self) -> List[int]:
        return list(self.levels)

    def committed_levels(self) -> List[int]:
        return list(self.levels)

    def snapshot(self):
        return (list(self.buf), list(self.levels), self._run)

    def restore(self, snap) -> None:
        buf, levels, run = snap
        self.buf, self.levels, self._run = list(buf), list(levels), run


def load_prefix_free_vocab(path: str) -> List[bytes]:
    toks = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                toks.append(bytes.fromhex(line))
    return toks


# ---------------------------------------------------------------------------
# Artifact builders (CLI)
# ---------------------------------------------------------------------------

def _iter_doc_bytes(data_path: str, n_bytes: int):
    got = 0
    with open(data_path) as f:
        for line in f:
            try:
                text = json.loads(line).get("text") or ""
            except Exception:
                continue
            if not text:
                continue
            bs = text.encode()
            yield bs
            got += len(bs)
            if got >= n_bytes:
                return


def build_artifacts(data_path: str, tokenizer_path: str, out_dir: str, n_bytes: int = 20_000_000,
                    orders=(8, 6, 4, 3, 2, 1), min_support: int = 4, max_run: int = 16,
                    pf_max_keep: int = 32768, holdout_frac: float = 0.05):
    """One pass over the data builds BOTH artifacts: the distilled predictor tables (labels =
    offline real-BPE before-root mask) and the prefix-free vocab (frequencies = real BPE token
    usage). Reports held-out imitation accuracy (V5) and bytes/patch (V5+V6 vs teacher)."""
    import os
    from apps.aunet.data.regex_cutting import RegexArgs, RegexPool

    pool = RegexPool(RegexArgs(strategy={"bpe_br": "1@1"}, bpe_tokenizer_path=tokenizer_path,
                               bpe_online=False))
    enc = getattr(pool.bpe_tokenizer, "tkt_model", pool.bpe_tokenizer)

    docs = list(_iter_doc_bytes(data_path, n_bytes))
    n_hold = max(1, int(len(docs) * holdout_frac))
    train_docs, hold_docs = docs[:-n_hold], docs[-n_hold:]
    logger.info(f"distill: {len(train_docs)} train docs / {len(hold_docs)} held-out")

    hashes = {k: [] for k in orders}
    labels = {k: [] for k in orders}
    tok_counts = {}
    n_lab_bytes = 0
    for bs in train_docs:
        b_list = list(bs)
        lab = np.asarray(pool._offline_levels_mask(b_list), dtype=np.uint8)
        lab = (lab > 0).astype(np.uint8)
        arr = np.asarray(b_list, dtype=np.uint8)
        n_lab_bytes += len(arr)
        for k in orders:
            h = _fnv_hash_windows(arr, k)
            if len(h):
                hashes[k].append(h)
                labels[k].append(lab[k - 1:])
        for tid in enc.encode(bs.decode(), allowed_special=set()):
            tok_counts[tid] = tok_counts.get(tid, 0) + 1

    prior = float(np.mean(np.concatenate(labels[orders[-1]]))) if labels[orders[-1]] else 0.25
    out = {"orders": np.asarray(orders, dtype=np.int64), "prior": np.float64(prior),
           "max_run": np.int64(max_run)}
    for k in orders:
        if not hashes[k]:
            out[f"k{k}_keys"] = np.empty(0, dtype=np.uint64)
            out[f"k{k}_p"] = np.empty(0, dtype=np.uint8)
            continue
        h = np.concatenate(hashes[k]); l = np.concatenate(labels[k]).astype(np.int64)
        uniq, inv = np.unique(h, return_inverse=True)
        tot = np.bincount(inv, minlength=len(uniq))
        pos = np.bincount(inv, weights=l, minlength=len(uniq))
        keep = tot >= min_support
        p = (pos[keep] / tot[keep] * 255.0).round().astype(np.uint8)
        out[f"k{k}_keys"] = uniq[keep]          # np.unique output is sorted
        out[f"k{k}_p"] = p
        logger.info(f"  order {k}: {keep.sum()}/{len(uniq)} contexts kept (support>={min_support})")

    os.makedirs(out_dir, exist_ok=True)
    distill_path = os.path.join(out_dir, "distilled_boundary.npz")
    np.savez_compressed(distill_path, **out)
    logger.info(f"distilled predictor -> {distill_path} (prior={prior:.3f}, {n_lab_bytes} bytes)")

    # ---- prefix-free vocab: value-greedy keep, reject prefix conflicts ----
    class _N:
        __slots__ = ["ch", "kept", "kept_below"]
        def __init__(self):
            self.ch = {}; self.kept = False; self.kept_below = 0
    root = _N()

    def _try_keep(tok: bytes) -> bool:
        node, path = root, []
        for b in tok:
            if node.kept:
                return False                     # a kept token is a proper prefix of tok
            nxt = node.ch.get(b)
            if nxt is None:
                nxt = node.ch[b] = _N()
            path.append(node); node = nxt
        if node.kept or node.kept_below:
            return False                         # tok already kept / is a prefix of a kept token
        node.kept = True
        for p in path:
            p.kept_below += 1
        return True

    cand = []
    for tid, c in tok_counts.items():
        try:
            tb = enc.decode_single_token_bytes(tid)
        except Exception:
            continue
        if len(tb) >= 2:
            cand.append((c * (len(tb) - 1), tb))  # bytes saved vs single-byte patches
    cand.sort(key=lambda x: -x[0])
    kept = []
    for v, tb in cand:
        if len(kept) >= pf_max_keep:
            break
        if _try_keep(tb):
            kept.append(tb)
    pf_path = os.path.join(out_dir, "prefix_free_vocab.txt")
    with open(pf_path, "w") as f:
        f.write("# prefix-free boundary vocab (hex), value = freq*(len-1)\n")
        for tb in kept:
            f.write(tb.hex() + "\n")
    logger.info(f"prefix-free vocab -> {pf_path} ({len(kept)} tokens kept of {len(cand)} candidates)")

    # ---- held-out report ----
    from apps.aunet.data.byte_trie import ByteTrie
    pred = DistilledBoundaryPredictor(distill_path)
    pf_trie = ByteTrie()
    for tb in kept:
        pf_trie.insert(tb)
    agree = tot_b = teach_p = v5_p = v6_p = 0
    for bs in hold_docs:
        b_list = list(bs)
        teach = [1 if v > 0 else 0 for v in pool._offline_levels_mask(b_list)]
        v5 = pred.mask01(b_list)
        v6_ends = pf_trie.boundaries(b_list, mode="prefix_free")
        agree += sum(1 for a, b in zip(teach, v5) if a == b)
        tot_b += len(teach); teach_p += sum(teach); v5_p += sum(v5); v6_p += len(v6_ends)
    if tot_b:
        logger.info(f"HELD-OUT: V5 imitation acc={agree/tot_b:.4f}; bytes/patch "
                    f"teacher={tot_b/max(teach_p,1):.2f} V5={tot_b/max(v5_p,1):.2f} "
                    f"V6={tot_b/max(v6_p,1):.2f}")
    return distill_path, pf_path


# ---------------------------------------------------------------------------
# Scaling probe (CLI `probe`): does the distilled table need more than 20MB?
# ---------------------------------------------------------------------------

def _offline_pairs(docs, pool):
    """Yield (bytes uint8, before-root label uint8) per doc — the offline real-BPE teacher mask.
    Factored out so the probe can run the (expensive) offline tokenization ONCE per doc and reuse
    it across every table size."""
    for bs in docs:
        b_list = list(bs)
        lab = (np.asarray(pool._offline_levels_mask(b_list), dtype=np.uint8) > 0).astype(np.uint8)
        yield np.asarray(b_list, dtype=np.uint8), lab


def _build_distill_out(pairs, orders=(8, 6, 4, 3, 2, 1), min_support=4, max_run=16,
                       collapse_every=50_000_000):
    """Build the distilled-predictor dict (same npz schema as build_artifacts) from an iterable of
    (bytes, label) pairs, aggregating in BOUNDED memory: raw window hashes are collapsed into running
    per-order (key, pos, tot) tables every collapse_every bytes. Peak memory ~ one chunk of windows +
    the running unique-context tables, so unlike build_artifacts' all-hashes-in-RAM accumulator this
    scales past a few hundred MB. Returns (out_dict, n_label_bytes)."""
    run = {k: (np.empty(0, np.uint64), np.empty(0, np.int64), np.empty(0, np.int64)) for k in orders}
    buf_h = {k: [] for k in orders}
    buf_l = {k: [] for k in orders}

    def _collapse():
        for k in orders:
            if not buf_h[k]:
                continue
            h = np.concatenate(buf_h[k])
            l = np.concatenate(buf_l[k]).astype(np.int64)
            uniq, inv = np.unique(h, return_inverse=True)
            pos = np.bincount(inv, weights=l, minlength=len(uniq)).astype(np.int64)
            tot = np.bincount(inv, minlength=len(uniq)).astype(np.int64)
            rk, rp, rt = run[k]
            mk = np.concatenate([rk, uniq])
            u2, inv2 = np.unique(mk, return_inverse=True)          # u2 sorted -> searchsorted-ready
            run[k] = (
                u2,
                np.bincount(inv2, weights=np.concatenate([rp, pos]), minlength=len(u2)).astype(np.int64),
                np.bincount(inv2, weights=np.concatenate([rt, tot]), minlength=len(u2)).astype(np.int64),
            )
            buf_h[k] = []
            buf_l[k] = []

    n_lab_bytes = seen = 0
    for arr, lab in pairs:
        n_lab_bytes += len(arr)
        seen += len(arr)
        for k in orders:
            h = _fnv_hash_windows(arr, k)
            if len(h):
                buf_h[k].append(h)
                buf_l[k].append(lab[k - 1:])
        if seen >= collapse_every:
            _collapse()
            seen = 0
    _collapse()

    _, rp_low, rt_low = run[orders[-1]]                            # prior = mean teacher label
    prior = float(rp_low.sum() / rt_low.sum()) if rt_low.sum() else 0.25
    out = {"orders": np.asarray(orders, dtype=np.int64), "prior": np.float64(prior),
           "max_run": np.int64(max_run)}
    for k in orders:
        rk, rp, rt = run[k]
        keep = rt >= min_support
        if not keep.any():
            out[f"k{k}_keys"] = np.empty(0, dtype=np.uint64)
            out[f"k{k}_p"] = np.empty(0, dtype=np.uint8)
            continue
        out[f"k{k}_keys"] = rk[keep]                               # stays sorted under boolean mask
        out[f"k{k}_p"] = (rp[keep] / rt[keep] * 255.0).round().astype(np.uint8)
    return out, n_lab_bytes


def scaling_probe(data_path, tokenizer_path, sizes_mb=(20, 200, 2000), holdout_mb=20.0,
                  orders=(8, 6, 4, 3, 2, 1), min_support=4, max_run=16, out_csv=None):
    """Build the distilled predictor at several distill-data sizes and report, on ONE fixed held-out
    set, how table quality scales — so you can pick the smallest distill set on the plateau instead
    of guessing (see generation_available_trick_on_offline_BPEByte.md, Phase 3 / S1). Reported per
    size: unique contexts kept, imitation accuracy vs offline BPE, bytes/patch (compare to the teacher
    line), long-order hit rate (fraction of byte decisions made by an order k>=6 vs backing off to
    k<=2 / the prior), and the prior-fallback rate. Acc/bytes-per-patch flattening => more distill
    data is wasted. Distill data is sampled from the SAME stream as training, so this is a volume
    probe, not a distribution-coverage probe.

    Sizes are nested (each smaller table is a byte-prefix of the larger); the held-out set is the
    next holdout_mb of docs AFTER the largest training prefix, hence disjoint from every table."""
    from apps.aunet.data.regex_cutting import RegexArgs, RegexPool

    sizes = sorted({int(s * 1_000_000) for s in sizes_mb})
    max_train = sizes[-1]
    holdout_bytes = int(holdout_mb * 1_000_000)

    train_docs, hold_docs, got = [], [], 0
    for bs in _iter_doc_bytes(data_path, max_train + holdout_bytes):
        if got < max_train:
            train_docs.append(bs)
            got += len(bs)
        else:
            hold_docs.append(bs)
    if got < max_train:
        logger.warning(f"probe: only {got/1e6:.1f}MB of distill data available < largest requested "
                       f"size {max_train/1e6:.0f}MB — larger sizes are capped to the data.")
    if not hold_docs:
        raise SystemExit("probe: no held-out docs left; supply more data than (largest size + holdout).")

    pool = RegexPool(RegexArgs(strategy={"bpe_br": "1@1"}, bpe_tokenizer_path=tokenizer_path,
                               bpe_online=False))

    # Tokenize once, reuse across sizes. Holds the train byte/label arrays in RAM (~2x the largest
    # size); if that is too big, run with a smaller top size.
    train_pairs = list(_offline_pairs(train_docs, pool))
    cum = np.cumsum([len(a) for a, _ in train_pairs]) if train_pairs else np.zeros(0, dtype=np.int64)
    hold_pairs = list(_offline_pairs(hold_docs, pool))
    hold_tot = int(sum(len(a) for a, _ in hold_pairs))
    teach_p = int(sum(int(lab.sum()) for _, lab in hold_pairs))

    rows = []
    for size in sizes:
        if len(cum) == 0:
            break
        n_docs = min(int(np.searchsorted(cum, size, side="left")) + 1, len(train_pairs))
        used_bytes = int(cum[n_docs - 1])
        out, _ = _build_distill_out(iter(train_pairs[:n_docs]), orders=orders,
                                    min_support=min_support, max_run=max_run)
        pred = DistilledBoundaryPredictor.from_arrays(out)
        n_ctx = int(sum(len(out[f"k{k}_keys"]) for k in orders))

        agree = v5_p = long_hits = prior_fb = 0
        for arr, lab in hold_pairs:
            b_list = arr.tolist()
            v5 = np.asarray(pred.mask01(b_list), dtype=np.uint8)
            ords = pred.deciding_orders(b_list)
            agree += int(np.sum(lab == v5))
            v5_p += int(v5.sum())
            long_hits += int(np.sum(ords >= 6))
            prior_fb += int(np.sum(ords == 0))
        row = {"distill_MB": round(used_bytes / 1e6, 1), "contexts": n_ctx,
               "imitation_acc": round(agree / max(hold_tot, 1), 4),
               "bytes_per_patch": round(hold_tot / max(v5_p, 1), 3),
               "long_order_rate": round(long_hits / max(hold_tot, 1), 4),
               "prior_fallback_rate": round(prior_fb / max(hold_tot, 1), 4)}
        rows.append(row)
        logger.info(f"  {row['distill_MB']:>7}MB  ctx={n_ctx:>9}  acc={row['imitation_acc']:.4f}  "
                    f"b/patch={row['bytes_per_patch']:.3f}  long(k>=6)={row['long_order_rate']:.4f}  "
                    f"prior={row['prior_fallback_rate']:.4f}")
        if used_bytes < size:          # ran out of data; bigger requested sizes would be identical
            break

    logger.info(f"teacher bytes/patch={hold_tot/max(teach_p,1):.3f} on {hold_tot/1e6:.1f}MB held-out "
                f"({len(hold_pairs)} docs)")
    if out_csv and rows:
        import csv
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        logger.info(f"probe csv -> {out_csv}")
    return rows


def _parse_cli(argv=None):
    import sys
    p = argparse.ArgumentParser(prog="boundary_distill")
    sub = p.add_subparsers(dest="cmd")

    pb = sub.add_parser("build", help="build distilled predictor + prefix-free vocab artifacts")
    pb.add_argument("--data", required=True)
    pb.add_argument("--tokenizer", required=True)
    pb.add_argument("--out-dir", required=True)
    pb.add_argument("--n-bytes", type=int, default=20_000_000)
    pb.add_argument("--pf-max-keep", type=int, default=32768)

    pp = sub.add_parser("probe", help="scaling probe: distilled-table quality vs distill-data size")
    pp.add_argument("--data", required=True)
    pp.add_argument("--tokenizer", required=True)
    pp.add_argument("--sizes-mb", default="20,200,2000", help="comma-separated distill sizes in MB")
    pp.add_argument("--holdout-mb", type=float, default=20.0)
    pp.add_argument("--min-support", type=int, default=4)
    pp.add_argument("--max-run", type=int, default=16)
    pp.add_argument("--out-csv", default=None)

    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in {"build", "probe"}:
        argv = ["build"] + argv          # backward compat: bare flags == the original build CLI
    return p.parse_args(argv)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    a = _parse_cli()
    if a.cmd == "probe":
        sizes = tuple(float(x) for x in a.sizes_mb.split(",") if x.strip())
        scaling_probe(a.data, a.tokenizer, sizes_mb=sizes, holdout_mb=a.holdout_mb,
                      min_support=a.min_support, max_run=a.max_run, out_csv=a.out_csv)
    else:
        build_artifacts(a.data, a.tokenizer, a.out_dir, n_bytes=a.n_bytes, pf_max_keep=a.pf_max_keep)
