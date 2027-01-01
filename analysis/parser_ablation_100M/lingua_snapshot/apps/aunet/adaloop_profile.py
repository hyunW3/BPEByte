"""Profiler for the adaptive-looped-BPEByte arms (plan sections 7, 15, 22).

    .venv/bin/python -m apps.aunet.adaloop_profile --scale 30M
    .venv/bin/python -m apps.aunet.adaloop_profile --config apps/aunet/configs/adaloop/adaloop_100M_loopbpe.yaml

For each arm it reports, at a FIXED batch / sequence length / dtype / device:

  parameters (total and non-embedding)
  KV-cache bytes per byte-position
  estimated FLOPs/byte -- adaptive inference AND dense training, separately
  measured prefill latency + peak memory (forward only, inference_mode)
  measured train-step latency + peak memory (forward + backward)

DECODE latency is deliberately absent. The looped model has no incremental decoder yet: recursion
is dense-only (plan section 14 puts sparse inference after dense validation), and
apps/aunet/generate.py re-implements the forward pass for its cached path without the recursion.
Reporting a decode number now would mean either timing the dense path (which is not what the model
would ship as) or inventing one. When the sparse decoder lands, add it here.
"""

import argparse
import time

import torch
from omegaconf import OmegaConf

from apps.aunet.hierarchical import HierarchicalTransformer
from apps.aunet.looped import flops_report, kv_bytes_per_token
from apps.aunet.train import TrainArgs
from lingua.metrics import get_num_params

BOUNDARY_RATE = 0.2179          # measured; see adaloop_gen_configs.py


def load(path: str) -> TrainArgs:
    cfg = OmegaConf.merge(OmegaConf.structured(TrainArgs()), OmegaConf.load(path))
    args = OmegaConf.to_object(cfg)
    if args.model.max_seqlens[0] < 0:            # what train.py does before building the model
        args.model.max_seqlens[0] = args.data.seq_len
    args.model.vocab_size = 258
    return args


def timed(fn, warmup=3, iters=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters


def profile(path: str, batch_size: int, dtype=torch.bfloat16, dev="cuda") -> dict:
    args = load(path)
    m = args.model
    seqlen = args.data.seq_len
    model = HierarchicalTransformer(m).to(dev).to(dtype)
    model.init_weights()

    L, dim, hd = m.layers[0], m.dimensions[0], m.head_dims[0]
    nh = dim // hd
    rate = {"": 0.0, "online_bpe": BOUNDARY_RATE, "random": BOUNDARY_RATE,
            "periodic": 1.0 / m.loop_period, "uniform": 1.0}[m.loop_routing]
    inf = flops_report(dim=dim, n_layers=L, head_dim=hd, n_heads=nh, n_kv_heads=nh,
                       vocab_size=m.vocab_size, attn_ctx=seqlen // 2, boundary_rate=rate,
                       boundary_depth=m.loop_boundary_depth if m.loop_routing else 3,
                       multiple_of=m.block.multiple_of)
    dense = flops_report(dim=dim, n_layers=L, head_dim=hd, n_heads=nh, n_kv_heads=nh,
                         vocab_size=m.vocab_size, attn_ctx=seqlen // 2, boundary_rate=1.0,
                         boundary_depth=m.loop_boundary_depth if m.loop_routing else 3,
                         multiple_of=m.block.multiple_of)

    g = torch.Generator().manual_seed(0)
    ids = torch.randint(0, 256, (batch_size, seqlen), generator=g).to(dev)
    lm = (torch.rand(batch_size, seqlen, generator=g) < BOUNDARY_RATE).long().to(dev)
    tgt = torch.randint(0, 256, (batch_size, seqlen), generator=g).to(dev)
    zeros = torch.zeros_like(lm)

    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        prefill = timed(lambda: model(ids, lm.clone(), tgt, zeros, return_logits=True))
    prefill_mem = torch.cuda.max_memory_allocated() / 2 ** 30

    def step():
        loss = model(ids, lm.clone(), tgt, zeros)[0]
        loss.backward()
        model.zero_grad(set_to_none=True)

    torch.cuda.reset_peak_memory_stats()
    train = timed(step, warmup=2, iters=5)
    train_mem = torch.cuda.max_memory_allocated() / 2 ** 30

    total = get_num_params(model)
    embed = model.tok_embeddings.weight.numel() + model.vocab.weight.numel()
    tokens = batch_size * seqlen
    return dict(
        arm=args.name, layers=L, routing=m.loop_routing or "-",
        params=total, non_embed=total - embed,
        kv_kb=kv_bytes_per_token(L, nh, hd) / 1024,
        inf_flops=inf["total_flops_per_token"], dense_flops=dense["total_flops_per_token"],
        mean_R=inf["mean_recursion_count"] if m.loop_routing else 1.0,
        prefill_s=prefill, prefill_mem=prefill_mem,
        train_s=train, train_mem=train_mem,
        train_bps=tokens / train,
        measured_tflops=(3 * dense["total_flops_per_token"] * tokens / train / 1e12)
        if m.loop_routing else (3 * inf["total_flops_per_token"] * tokens / train / 1e12),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", choices=["30M", "100M"])
    ap.add_argument("--config", action="append", default=[])
    ap.add_argument("--batch-size", type=int, default=1)
    args = ap.parse_args()

    paths = list(args.config)
    if args.scale:
        import glob
        paths += sorted(glob.glob(f"apps/aunet/configs/adaloop/adaloop_{args.scale}_*.yaml"))
    assert paths, "give --scale or --config"

    print(f"device: {torch.cuda.get_device_name(0)}   torch {torch.__version__}   "
          f"dtype bf16   batch {args.batch_size}")
    hdr = (f"{'arm':<22} {'L':>3} {'routing':<10} {'params':>11} {'KV KB':>6} {'meanR':>6} "
           f"{'infGF/B':>8} {'trainGF/B':>10} {'prefill s':>10} {'pf GB':>7} "
           f"{'step s':>7} {'tr GB':>7} {'B/s':>9} {'TFLOP/s':>8}")
    print(hdr)
    print("-" * len(hdr))
    for p in paths:
        r = profile(p, args.batch_size)
        print(f"{r['arm']:<22} {r['layers']:>3} {r['routing']:<10} {r['params']:>11,} "
              f"{r['kv_kb']:>6.1f} {r['mean_R']:>6.3f} {r['inf_flops'] / 1e9:>8.3f} "
              f"{r['dense_flops'] / 1e9:>10.3f} {r['prefill_s']:>10.4f} {r['prefill_mem']:>7.2f} "
              f"{r['train_s']:>7.4f} {r['train_mem']:>7.2f} {r['train_bps']:>9.3e} "
              f"{r['measured_tflops']:>8.1f}")
        del r
        torch.cuda.empty_cache()
    print("\ninfGF/B   = adaptive inference GFLOPs per byte (forward)")
    print("trainGF/B = dense forward GFLOPs per byte; the training step costs ~3x this")
    print("decode latency: not measured -- the looped model has no incremental decoder yet "
          "(see the module docstring)")


if __name__ == "__main__":
    main()
