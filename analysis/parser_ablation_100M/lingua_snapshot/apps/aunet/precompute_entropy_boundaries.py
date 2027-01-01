"""Offline precompute of BLT-style entropy patch boundaries -> a content-addressed sqlite cache.

The entropy patch boundary for a document is a pure causal function of its bytes (the entropy
byte-LM + rule + theta), so it can be computed ONCE offline and reused at train and eval time.
This removes the expensive per-step entropy forward from the training loop (the on-the-fly path
ran at ~22.6 s/step in fp32; cached lookup is ~free, so training runs at plain-byte speed).

Storage: sqlite table `b(h BLOB PRIMARY KEY, m BLOB)` where
  h = md5(text.encode())                       # content key (order-independent; matches the loader,
                                               #   which segments each document's bytes independently)
  m = np.packbits(level_mask[:len])            # 1 bit / byte; bit i set == patch START at byte i
RegexPool reads this when `entropy_precompute_path` is set (see online_byte_boundaries /
get_levels_mask). Keyed by content, so worker interleaving / shuffling don't matter.

Speed: bf16 forward (~4.8x fp32 on A100). theta is re-calibrated on the bf16 forward so the cached
boundaries hit the target bytes/patch under the SAME precision the cache was built with.

CLI:
  python -m apps.aunet.precompute_entropy_boundaries \
      --ckpt <entropy_consolidated_dir> --shards <a.jsonl,b.jsonl> --out <cache.sqlite> \
      --rule monotonic --target-bps 4.5 --max-bytes 95e9 --batch-tokens 131072 [--theta T] [--fp32]
"""
import argparse
import hashlib
import json
import logging
import os
import sqlite3
import sys
import time

import numpy as np

logger = logging.getLogger()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")


def _iter_docs(shards):
    """Yield (md5_bytes, byte_list) per document across the shard files, in file order."""
    for path in shards:
        with open(path) as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    c = json.loads(line)
                except Exception:
                    continue
                text = c.get("text")
                if text is None:
                    text = c.get("content")
                if not text:
                    continue
                bs = text.encode()
                yield hashlib.md5(bs).digest(), list(bs)


def _hb_batched(em, torch, ids_2d, amp_dtype):
    """Per-byte surprise H_b[:, t] = entropy of p(x_t | x_<t) for a padded (bsz, seq) byte batch.
    Mirrors entropy_patch.entropy_level_mask_gpu: offset raw bytes by em.byte_offset, prepend
    em.bos_id, score original positions. `amp_dtype` is the autocast dtype (bfloat16/float16) or
    None for fp32. fp16's narrow range can overflow, so a non-finite forward is retried in fp32."""
    model = em.model
    dev = next(model.parameters()).device
    x = ids_2d.to(dev) + em.byte_offset                # raw bytes -> this model's byte token ids
    bsz, seq = x.shape
    bos = torch.full((bsz, 1), em.bos_id, dtype=torch.long, device=dev)
    x = torch.cat([bos, x], dim=1)
    with torch.no_grad():
        if amp_dtype is not None and dev.type == "cuda":
            with torch.autocast("cuda", dtype=amp_dtype):
                logits = model(x)
            if not torch.isfinite(logits).all():       # fp16 overflow guard -> fp32 recompute
                logits = model(x)
        else:
            logits = model(x)
        logp = torch.log_softmax(logits.float(), dim=-1)
        H = -(logp.exp() * logp).sum(dim=-1)          # (bsz, seq+1) nats
    return H[:, :seq]                                  # H_b[:, t] = surprise about ids_2d[:, t]


def _starts_from_hb(Hb_row, rule, theta):
    """patch-START indices for one real-length entropy row (np float32). hit[0] forced False."""
    if rule == "global":
        hit = Hb_row > theta
    else:  # monotonic
        dH = np.empty_like(Hb_row)
        dH[0] = 0.0
        dH[1:] = Hb_row[1:] - Hb_row[:-1]
        hit = dH > theta
    if len(hit):
        hit[0] = False
    return hit


def _calibrate(em, torch, docs_sample, rule, target_bps, cap, ov, amp_dtype):
    """theta s.t. mean bytes/patch == target over the sample, under the build precision. Reassembles
    each doc's full per-byte entropy from its chunks, then takes the decision value (H for global,
    dH for monotonic) at every position >=1 (position 0 is the forced first patch start)."""
    vals = []
    nseq = 0
    N = 0
    for _, bl in docs_sample:
        n = len(bl)
        if n == 0:
            continue
        nseq += 1
        N += n
        Hfull = np.empty(n, dtype=np.float64)
        for ctx_start, end, pos in _chunks(n, cap, ov):
            ids = torch.tensor([bl[ctx_start:end]], dtype=torch.long)
            Hb = _hb_batched(em, torch, ids, amp_dtype)[0].float().cpu().numpy()
            Hfull[pos:end] = Hb[pos - ctx_start:end - ctx_start]
        if n < 2:
            continue
        vals.append(Hfull[1:] if rule == "global" else (Hfull[1:] - Hfull[:-1]))
    if not vals:
        return 0.0
    vs = np.sort(np.concatenate(vals))[::-1]
    ti = N / target_bps - nseq
    ii = max(0, min(int(round(ti)), len(vs) - 1))
    return float(vs[ii])


def _chunks(n, cap, ov):
    """(ctx_start, end, pos) windows covering [0,n): keep [pos,end), prepend `ov` left-context so kept
    bytes keep a full receptive field (the model's sliding_window). The WINDOW [ctx_start,end) is
    capped at `cap` bytes (+BOS <= max_seqlen), advancing `cap-ov` new bytes per chunk."""
    pos = 0
    while pos < n:
        ctx_start = pos if pos == 0 else max(0, pos - ov)
        end = min(ctx_start + cap, n)
        yield ctx_start, end, pos
        pos = end


def _doc_mask(em, torch, byte_list, rule, theta, cap, ov, amp_dtype):
    """Full per-byte 0/1 patch-start mask for one document (handles arbitrary length via chunking)."""
    n = len(byte_list)
    mask = np.zeros(n, dtype=np.uint8)
    for ctx_start, end, pos in _chunks(n, cap, ov):
        ids = torch.tensor([byte_list[ctx_start:end]], dtype=torch.long)
        Hb = _hb_batched(em, torch, ids, amp_dtype)[0].float().cpu().numpy()
        hit = _starts_from_hb(Hb, rule, theta)
        for i in range(pos - ctx_start, len(hit)):
            if hit[i]:
                mask[ctx_start + i] = 1
    return mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--shards", required=True, help="comma-separated jsonl paths")
    ap.add_argument("--out", required=True, help="sqlite cache path")
    ap.add_argument("--rule", default="monotonic", choices=["global", "monotonic"])
    ap.add_argument("--theta", type=float, default=None, help="if unset, calibrate to --target-bps")
    ap.add_argument("--target-bps", type=float, default=4.5)
    ap.add_argument("--max-bytes", type=float, default=95e9)
    ap.add_argument("--batch-tokens", type=int, default=131072, help="max bytes per GPU forward batch")
    ap.add_argument("--max-doc", type=int, default=200000, help="skip pathologically long docs")
    ap.add_argument("--fp32", action="store_true", help="build in fp32 (slow; matches fp32 calibration)")
    ap.add_argument("--fp16", action="store_true", help="autocast fp16 (finer mantissa than bf16, closer to fp32; same speed)")
    ap.add_argument("--device", default="cuda", help="cuda / cpu (cpu only for small smoke tests)")
    ap.add_argument("--commit-every", type=int, default=20000)
    ap.add_argument("--num-shards", type=int, default=1, help="split docs across N processes (one per GPU)")
    ap.add_argument("--shard-id", type=int, default=0, help="this process's shard index in [0,num_shards)")
    ap.add_argument("--calibrate-only", action="store_true", help="print calibrated theta and exit")
    args = ap.parse_args()

    import torch
    from apps.aunet.data.entropy_patch import EntropyModel
    if args.fp32 or args.device != "cuda":
        amp_dtype = None
    elif args.fp16:
        amp_dtype = torch.float16
    else:
        amp_dtype = torch.bfloat16
    if amp_dtype is not None:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    _prec = "fp32" if amp_dtype is None else ("fp16" if amp_dtype == torch.float16 else "bf16")
    em = EntropyModel(args.ckpt, device=args.device)
    cap = max(2, em.max_seqlen - 1)
    ov = min(max(int(getattr(em, "_ctx", 0)) or 512, 1), cap - 1)
    shards = [s for s in args.shards.split(",") if s]

    theta = args.theta
    if theta is None:
        sample = []
        for h, bl in _iter_docs(shards):
            if 1 < len(bl) <= args.max_doc:
                sample.append((h, bl))
            if len(sample) >= 1200:
                break
        theta = _calibrate(em, torch, sample, args.rule, args.target_bps, cap, ov, amp_dtype)
        logger.info(f"calibrated theta={theta:.4f} (rule={args.rule} target_bps={args.target_bps} "
                    f"precision={_prec})")
    else:
        logger.info(f"using provided theta={theta:.4f}")
    if args.calibrate_only:
        print(f"ENTROPY_THETA={theta:.6f}")
        return

    conn = sqlite3.connect(args.out)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("CREATE TABLE IF NOT EXISTS b(h BLOB PRIMARY KEY, m BLOB)")
    conn.execute("CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT)")
    for k, v in [("rule", args.rule), ("theta", repr(theta)), ("ckpt", args.ckpt),
                 ("precision", _prec), ("target_bps", repr(args.target_bps))]:
        conn.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (k, v))
    conn.commit()
    have = {row[0] for row in conn.execute("SELECT h FROM b")}
    logger.info(f"resume: {len(have)} docs already cached")

    # length-bucketed batching: accumulate docs whose lengths are similar, flush by token budget
    batch, total_bytes, n_docs, n_bound, t0 = [], 0, 0, 0, time.time()

    def flush(batch):
        nonlocal n_bound
        if not batch:
            return
        maxlen = max(len(bl) for _, bl in batch)
        if maxlen > cap:  # long docs -> per-doc chunked
            for h, bl in batch:
                m = _doc_mask(em, torch, bl, args.rule, theta, cap, ov, amp_dtype)
                n_bound += int(m.sum())
                conn.execute("INSERT OR REPLACE INTO b VALUES (?,?)",
                             (h, np.packbits(m).tobytes()))
            return
        ids = torch.zeros((len(batch), maxlen), dtype=torch.long)
        for i, (_, bl) in enumerate(batch):
            ids[i, :len(bl)] = torch.tensor(bl, dtype=torch.long)
        Hb = _hb_batched(em, torch, ids, amp_dtype).float().cpu().numpy()
        for i, (h, bl) in enumerate(batch):
            L = len(bl)
            hit = _starts_from_hb(Hb[i, :L], args.rule, theta)
            m = hit.astype(np.uint8)
            n_bound += int(m.sum())
            conn.execute("INSERT OR REPLACE INTO b VALUES (?,?)", (h, np.packbits(m).tobytes()))

    pending = [0]
    proc_bytes = [0]   # bytes actually processed by THIS shard (for throughput)

    def drain(buf):
        # LENGTH-BUCKET: sort the buffered docs by length so each token-budget batch is near-uniform
        # length -> minimal padding waste (the dominant cost when docs vary widely in length).
        buf.sort(key=lambda hb: len(hb[1]))
        i = 0
        while i < len(buf):
            batch, bt = [], 0
            while i < len(buf) and bt < args.batch_tokens and len(batch) < 2048:
                batch.append(buf[i]); bt += len(buf[i][1]); i += 1
            flush(batch)
            n = len(batch)
            proc_bytes[0] += sum(len(bl) for _, bl in batch)
            pending[0] += n
            if pending[0] >= args.commit_every:
                conn.commit(); pending[0] = 0
                el = time.time() - t0
                mbps = proc_bytes[0] / 1e6 / max(el, 1e-9)
                logger.info(f"{proc_bytes[0]/1e9:.2f} GB done, {mbps:.2f} MB/s, "
                            f"mean_bps={proc_bytes[0]/max(n_bound,1):.2f}, "
                            f"ETA {((args.max_bytes/args.num_shards - proc_bytes[0])/1e6/max(mbps,1e-9))/3600:.1f}h")

    BUF_BYTES = max(args.batch_tokens * 24, 12_000_000)  # ~12MB buffer before each length-sort
    buf, buf_bytes, gidx = [], 0, -1
    for h, bl in _iter_docs(shards):
        if total_bytes >= args.max_bytes:
            break
        if len(bl) < 1 or len(bl) > args.max_doc:
            continue
        gidx += 1
        total_bytes += len(bl)              # global budget counter (same across shards -> same stop)
        if gidx % args.num_shards != args.shard_id:
            continue                        # another shard owns this doc
        if h in have:
            continue
        buf.append((h, bl)); buf_bytes += len(bl)
        if buf_bytes >= BUF_BYTES:
            drain(buf); buf, buf_bytes = [], 0
    drain(buf)
    conn.commit()
    conn.close()
    logger.info(f"DONE: {proc_bytes[0]/1e9:.2f} GB, theta={theta:.4f}, "
                f"mean bytes/patch={proc_bytes[0]/max(n_bound,1):.3f} -> {args.out}")


if __name__ == "__main__":
    main()
