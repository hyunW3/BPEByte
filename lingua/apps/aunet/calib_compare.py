"""Compare entropy-patch theta calibrated on TRAIN vs VAL shards for one entropy model.

Reuses the exact loader / forward / chunking from precompute_entropy_boundaries so the numbers
match how the cached boundaries were actually built (same bf16 forward, same windowing).

For a fixed target bytes/patch (BLT operating point), reports:
  theta_train          : theta calibrated on N docs from a *.chunk.*.jsonl (training) shard
  theta_val            : theta calibrated on N docs from the held-out .val.jsonl shard
  bps_val @ theta_train: achieved bytes/patch on VAL when the TRAIN-calibrated theta is applied
                         (the number that matters: does the in-distribution theta hold out-of-sample?)
  bps_train @ theta_val: symmetric cross-check
  meanH train/val      : mean per-byte entropy (nats) -> overfit gap of the entropy model itself

Usage:
  python -m apps.aunet.calib_compare --ckpt <consolidated> \
      --train /tmp/calib_train.jsonl --val /tmp/calib_val.jsonl \
      --rule monotonic --target-bps 4.5 --n 2000 [--fp32]
"""
import argparse
import numpy as np

from apps.aunet.precompute_entropy_boundaries import _iter_docs, _hb_batched, _chunks
from apps.aunet.data.entropy_patch import EntropyModel


def doc_entropy(em, torch, byte_list, cap, ov, amp_dtype):
    """Full per-byte entropy (nats) for one doc, reassembled from windowed chunks (== _calibrate)."""
    n = len(byte_list)
    Hfull = np.empty(n, dtype=np.float64)
    for ctx_start, end, pos in _chunks(n, cap, ov):
        ids = torch.tensor([byte_list[ctx_start:end]], dtype=torch.long)
        Hb = _hb_batched(em, torch, ids, amp_dtype)[0].float().cpu().numpy()
        Hfull[pos:end] = Hb[pos - ctx_start:end - ctx_start]
    return Hfull


def collect(em, torch, shard, n, rule, cap, ov, amp_dtype, max_doc=200000):
    """Decision values (dH for monotonic, H for global) over n docs; total bytes; #seqs; sum H."""
    vals, total_bytes, nseq, sumH, sumN = [], 0, 0, 0.0, 0
    for _, bl in _iter_docs([shard]):
        if not (1 < len(bl) <= max_doc):
            continue
        Hfull = doc_entropy(em, torch, bl, cap, ov, amp_dtype)
        total_bytes += len(bl)
        nseq += 1
        sumH += float(Hfull.sum()); sumN += len(bl)
        vals.append(Hfull[1:] if rule == "global" else (Hfull[1:] - Hfull[:-1]))
        if nseq >= n:
            break
    vals = np.concatenate(vals)
    return vals, total_bytes, nseq, sumH / max(sumN, 1)


def theta_for_target(vals, total_bytes, nseq, target_bps):
    """theta s.t. mean bytes/patch == target (exact, == _calibrate): patches = total_bytes/target,
    rule-starts = patches - nseq; pick the value at that rank in the descending decision values."""
    vs = np.sort(vals)[::-1]
    ti = total_bytes / target_bps - nseq
    ii = max(0, min(int(round(ti)), len(vs) - 1))
    return float(vs[ii])


def bps_under(theta, vals, total_bytes, nseq):
    """Achieved bytes/patch if `theta` is applied: patches = nseq forced + #(decision value > theta)."""
    n_rule = int((vals > theta).sum())
    return total_bytes / max(nseq + n_rule, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--rule", default="monotonic", choices=["global", "monotonic"])
    ap.add_argument("--target-bps", type=float, default=4.5)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    import torch
    if args.fp32 or args.device != "cuda":
        amp_dtype = None
    elif args.fp16:
        amp_dtype = torch.float16
    else:
        amp_dtype = torch.bfloat16
    if amp_dtype is not None:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    prec = "fp32" if amp_dtype is None else ("fp16" if amp_dtype == torch.float16 else "bf16")

    em = EntropyModel(args.ckpt, device=args.device)
    cap = max(2, em.max_seqlen - 1)
    ov = min(max(int(getattr(em, "_ctx", 0)) or 512, 1), cap - 1)

    vt, bt, st, mht = collect(em, torch, args.train, args.n, args.rule, cap, ov, amp_dtype)
    vv, bv, sv, mhv = collect(em, torch, args.val, args.n, args.rule, cap, ov, amp_dtype)

    th_train = theta_for_target(vt, bt, st, args.target_bps)
    th_val = theta_for_target(vv, bv, sv, args.target_bps)

    bps_val_at_train = bps_under(th_train, vv, bv, sv)
    bps_train_at_val = bps_under(th_val, vt, bt, st)
    bps_train_at_train = bps_under(th_train, vt, bt, st)  # sanity ~ target
    bps_val_at_val = bps_under(th_val, vv, bv, sv)         # sanity ~ target

    print("CALIB_RESULT " + " ".join(f"{k}={v}" for k, v in [
        ("tag", args.tag), ("prec", prec), ("rule", args.rule), ("target_bps", args.target_bps),
        ("n_train", st), ("n_val", sv), ("bytes_train", bt), ("bytes_val", bv),
        ("meanH_train", f"{mht:.4f}"), ("meanH_val", f"{mhv:.4f}"), ("meanH_gap", f"{mhv - mht:.4f}"),
        ("theta_train", f"{th_train:.4f}"), ("theta_val", f"{th_val:.4f}"),
        ("theta_gap", f"{th_val - th_train:.4f}"),
        ("bps_train@train", f"{bps_train_at_train:.3f}"), ("bps_val@val", f"{bps_val_at_val:.3f}"),
        ("bps_val@theta_train", f"{bps_val_at_train:.3f}"),
        ("bps_train@theta_val", f"{bps_train_at_val:.3f}"),
    ]))


if __name__ == "__main__":
    main()
