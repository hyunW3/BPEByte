# Copyright (c) Meta Platforms, Inc. and affiliates.
"""
Full / Partial BPB for the HYBRID prefill/decode PoC (PoC/hybrid_prefill_decode_tokenization_en.md).

Teacher-forced, full-sequence byte scoring (uses the training-time forward with return_logits=True,
NOT the incremental generator) so we can split per-byte NLL by region_mask exactly:

  * Full BPB    = sum NLL over ALL byte predictions / total bytes            (leak-contaminated: the
                  prefill region is non-causal -> SECONDARY diagnostic only, per §3.4)
  * Partial BPB = sum NLL over DECODE-region bytes / decode bytes            (leak-free root_greedy
                  region = the actual generation regime -> PRIMARY metric)

The eval boundary is EXPLICIT (a fixed b/N grid, §3.4), applied identically to every model, and the
snap is BACKWARD (identical to training, §3.2/§5.1). Byte-weighted global reduction; specials
(BOS 256 / EOS 257) never enter the byte denominator (targets are raw bytes, all < 256).

Run (1 GPU):
  TMPDIR=/var/tmp torchrun --nproc-per-node 1 -m apps.aunet.eval_hybrid_bpb \
      --ckpt runs/poc/hybrid_p1b1/checkpoints/<step> \
      --prefill offline_leaf --fracs 0.25,0.5,0.75 --max_docs 400 --max_bytes 8192
The C_online control is scored the SAME way (it just ignores the prefill region -> Partial==Full up
to the boundary split); pass --prefill offline_leaf --force_hybrid to score a non-hybrid ckpt under
the same boundary grid for a matched Partial-BPB comparison.
"""
import argparse
import math
import os
from collections import defaultdict

import torch
import torch.nn.functional as F

from lingua.distributed import get_global_rank, get_world_size
from lingua.checkpoint import CONSOLIDATE_FOLDER, consolidate_checkpoints
from apps.aunet.hierarchical import HierarchicalTransformer, HierarchicalArgs
from apps.aunet.generate import load_consolidated_model_and_tokenizer
from apps.aunet.data.data import init_choice_state, setup_sources

LN2 = math.log(2.0)
BOS = 256


def _read_val_texts(train_cfg, max_docs):
    """Read validation docs from the training sources' *.val.jsonl (mirrors eval.eval_on_val)."""
    srcs = {}
    for src in train_cfg.data.sources:
        srcs[os.path.join(train_cfg.data.root_dir, src)] = 1.0
    multi_state = init_choice_state("", srcs, 0, get_global_rank(), get_world_size(), "*.val.jsonl")
    path_to_iter = setup_sources(multi_state)
    texts = []
    for src in path_to_iter:
        it = path_to_iter[src]
        for step, (content, state) in enumerate(it):
            if state["current_iter"] > 0 or step >= max_docs:
                break
            texts.append(content["text"] if "text" in content else content["content"])
        if len(texts) >= max_docs:
            break
    return texts[:max_docs]


@torch.no_grad()
def score_doc(model, regex_pool, text, boundary, max_bytes, seqlen):
    """Return (per-byte-NLL tensor [n], region-over-bytes [n]) for one doc at an explicit
    backward-snapped boundary. NLL_t predicts byte t; region over bytes aligns to the PREDICTED byte.

    The training forward is hardwired to the native `seqlen` (a self.position arange(seqlen) buffer
    in the up-transition), so we PAD each doc to `seqlen` and score only the first n real positions.
    Padding is at the END behind a sealing boundary, so the causal model's real-byte reps are
    unaffected; docs are capped to max_bytes (<= the byte-encoder sliding window) for exact sdpa."""
    clip_text = text.encode()[:max_bytes].decode("utf-8", errors="ignore")
    byte_seq = list(clip_text.encode())
    n = len(byte_seq)
    if n == 0 or n + 1 >= seqlen:
        return None, None
    # aligned masks (BOS at index 0, length n+1); region_mask[p+1] is the region of byte p
    level_mask, region_mask = regex_pool.hybrid_levels_mask(
        clip_text, add_bos=1, add_eos=0, boundary=boundary,
    )
    L = n + 1
    # pad input to the native seqlen; seal real content with a boundary at index L so the trailing
    # pad bytes form their own patch and cannot contaminate the last real patch's pooled rep.
    ids = torch.zeros(seqlen, dtype=torch.long)
    ids[0] = BOS
    ids[1:L] = torch.tensor(byte_seq, dtype=torch.long)
    lm = torch.zeros(seqlen, dtype=torch.long)
    lm[:L] = torch.tensor(level_mask[:L], dtype=torch.long)
    lm[L] = 1  # sealing boundary (start of the pad patch)
    # bsz=2 (duplicate): MaxSumMask.forward does .squeeze(), which collapses the batch dim at bsz=1.
    input_ids = ids.unsqueeze(0).repeat(2, 1).cuda()
    lm = lm.unsqueeze(0).repeat(2, 1).cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        # attn_impl="sdpa": portable (B200 eager). create_causal_mask -> "causal" (full-causal),
        # EXACT for the byte encoder iff the doc fits its sliding window (<= max_bytes cap).
        logits = model(input_ids, lm, input_ids, torch.zeros_like(lm), return_logits=True, attn_impl="sdpa")
    # positions 0..n-1 predict byte_seq[0..n-1] (= input_ids[1..n]); row 0 of the dup batch
    pred = logits[0, :n].float()                            # [n, V]
    tgt = torch.tensor(byte_seq, dtype=torch.long).cuda()   # [n]
    nll = F.cross_entropy(pred, tgt, reduction="none")      # [n] nats, NLL_t predicts byte t
    region = torch.tensor(region_mask[1:L], dtype=torch.long).cuda()  # region of byte t
    return nll, region


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="checkpoint dir (or its consolidated/ dir)")
    ap.add_argument("--prefill", default="offline_leaf", choices=["offline_leaf", "offline_root", "bt"])
    ap.add_argument("--fracs", default="0.25,0.5,0.75", help="comma list of eval boundary b/N fractions")
    ap.add_argument("--max_docs", type=int, default=400)
    # Cap <= the byte-encoder sliding window (512 here) so the portable sdpa "causal" mask is EXACT
    # (window covers the whole doc). Larger caps would under-window the byte encoder -> biased BPB.
    ap.add_argument("--max_bytes", type=int, default=512)
    ap.add_argument("--force_hybrid", action="store_true",
                    help="score a non-hybrid ckpt under the hybrid boundary grid (matched Partial BPB)")
    ap.add_argument("--tokenizer_path", default=os.environ.get("TOKENIZER_PATH"))
    ap.add_argument("--data_root", default=os.environ.get("HYBRID_BPB_DATA_ROOT"),
                    help="override train_cfg.data.root_dir for the val shards (portability: the "
                         "checkpoint bakes its training host's path; point this at the local data dir)")
    args = ap.parse_args()

    if not torch.distributed.is_initialized():
        torch.distributed.init_process_group(backend="nccl")
    torch.cuda.set_device(get_global_rank() % torch.cuda.device_count())

    ckpt = args.ckpt
    cons = os.path.join(ckpt, CONSOLIDATE_FOLDER)
    if not os.path.exists(os.path.join(cons, "consolidated.pth")):
        cons = str(consolidate_checkpoints(ckpt)) if get_global_rank() == 0 else cons
    torch.distributed.barrier()

    model, tokenizer, regex_pool, train_cfg = load_consolidated_model_and_tokenizer(
        cons, model_cls=HierarchicalTransformer, model_args_cls=HierarchicalArgs,
        regex_bpe_tokenizer_path=args.tokenizer_path, regex_bpe_tokenizer_kind=None,
    )
    model.eval()

    # Force the hybrid parser on (a C_online ckpt trained without it still gets scored under the
    # SAME boundary grid, so its Partial BPB is a matched anchor for the hybrid cell).
    regex_pool.bpe_hybrid = True
    regex_pool.bpe_hybrid_prefill = args.prefill

    if args.data_root:
        # Portability: the checkpoint's train_cfg.data.root_dir is the training host's path; repoint
        # it at the local val shards so _read_val_texts finds *.val.jsonl on this machine.
        train_cfg.data.root_dir = args.data_root
    texts = _read_val_texts(train_cfg, args.max_docs)
    if get_global_rank() == 0:
        print(f"[hybrid-bpb] ckpt={ckpt} prefill={args.prefill} docs={len(texts)} "
              f"max_bytes={args.max_bytes} force_hybrid={args.force_hybrid}")

    import numpy as np
    def bootstrap_ci(nlls, bytes_, iters=2000):
        """95% CI on byte-weighted BPB by resampling DOCUMENTS (measurement noise on this eval set)."""
        nlls, bytes_ = np.asarray(nlls), np.asarray(bytes_)
        if bytes_.sum() == 0:
            return float("nan"), float("nan")
        rng = np.random.default_rng(0)
        m = len(nlls)
        idx = rng.integers(0, m, size=(iters, m))
        bpb = nlls[idx].sum(1) / (bytes_[idx].sum(1) * LN2)
        return float(np.percentile(bpb, 2.5)), float(np.percentile(bpb, 97.5))

    seqlen = int(train_cfg.data.seq_len)  # native training seq_len (pad target for the forward)
    fracs = [float(x) for x in args.fracs.split(",")]
    for frac in fracs:
        # per-doc accumulation (for bootstrap-over-docs CIs; eval uses 1 GPU so rank0 has all docs)
        f_nll, f_b, p_nll, p_b = [], [], [], []
        for text in texts:
            n = len(text.encode()[:args.max_bytes])
            if n == 0:
                continue
            nll, region = score_doc(model, regex_pool, text, boundary=int(frac * n),
                                    max_bytes=args.max_bytes, seqlen=seqlen)
            if nll is None:
                continue
            dec = region == 1
            f_nll.append(nll.sum().item()); f_b.append(nll.numel())
            p_nll.append(nll[dec].sum().item()); p_b.append(int(dec.sum().item()))
        if get_global_rank() == 0:
            fn, fb, pn, pb = sum(f_nll), sum(f_b), sum(p_nll), sum(p_b)
            full_bpb = fn / (fb * LN2) if fb else float("nan")
            part_bpb = pn / (pb * LN2) if pb else float("nan")
            flo, fhi = bootstrap_ci(f_nll, f_b)
            plo, phi = bootstrap_ci(p_nll, p_b)
            print(f"  b/N={frac:.2f}  Full BPB={full_bpb:.4f} [{flo:.4f},{fhi:.4f}]  "
                  f"Partial/decode BPB={part_bpb:.4f} [{plo:.4f},{phi:.4f}] "
                  f"({int(pb)} B, {100*pb/fb:.0f}% of seq)")


if __name__ == "__main__":
    main()
