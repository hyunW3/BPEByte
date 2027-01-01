"""Forward-latency benchmark for the FLAT llama baseline (apps/main LMTransformer).

Companion to bench_model_forward.py (which builds the hierarchical AU-Net model). llama is a
different model class in a different app, so it gets its own tiny harness. Same metric and JSON
schema so both feed one comparison table: sec/one-forward, tok/s, TFLOP/s, MFU.

Usage (from the `lingua/` dir):
    python -m apps.aunet.bench.bench_llama_forward config=apps/main/configs/llama_100M_cmp.yaml \
        bsz=4 seq_len=2048 peak_tflops=111 json_out=/path/models.jsonl
"""

from omegaconf import OmegaConf
import torch
try:
    from xformers.ops.fmha.dispatch import _set_use_fa3 as _xfmr_set_use_fa3
    _xfmr_set_use_fa3(False)
except Exception:
    pass

from apps.main.transformer import LMTransformer, LMTransformerArgs, get_num_flop_per_token
from apps.aunet.data.data import DataArgs
from lingua.tokenizer import build_tokenizer

_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def main():
    assert torch.cuda.is_available(), "needs a GPU"
    cli = OmegaConf.from_cli()
    file_cfg = OmegaConf.load(cli.config)
    del cli.config
    bsz = int(cli.pop("bsz", 0)) or None
    seq_len = int(cli.pop("seq_len", 0)) or None
    n_iters = int(cli.pop("n_iters", 30))
    warmup = int(cli.pop("warmup", 8))
    attn_impl = str(cli.pop("attn_impl", "fmha"))
    peak_tflops = float(cli.pop("peak_tflops", 0.0)) or None
    dtype_override = str(cli.pop("dtype", "")) or None
    json_out = str(cli.pop("json_out", "")) or None
    label = str(cli.pop("label", "")) or None

    margs: LMTransformerArgs = OmegaConf.to_object(
        OmegaConf.merge(OmegaConf.structured(LMTransformerArgs()), file_cfg.get("model", {}), cli)
    )
    data_args: DataArgs = OmegaConf.to_object(
        OmegaConf.merge(OmegaConf.structured(DataArgs()), file_cfg.get("data", {}))
    )
    dist_cfg = file_cfg.get("distributed", {})
    dtype = _DTYPES[dtype_override or dist_cfg.get("model_dtype", "bf16")]

    # Only load the tokenizer to discover vocab_size; skip it if vocab is given (its file may be
    # absent on this host, and synthetic random token ids don't need a real tokenizer).
    if margs.vocab_size < 0:
        margs.vocab_size = build_tokenizer(data_args.tokenizer.name, data_args.tokenizer.path).n_words
    bsz = bsz or data_args.batch_size
    seq_len = seq_len or data_args.seq_len
    margs.max_seqlen = seq_len  # apps/main/train.py: model.max_seqlen <- data.seq_len

    torch.manual_seed(margs.seed)
    model = LMTransformer(margs).to("cuda").to(dtype)
    try:
        model.init_weights()
    except Exception:
        model.reset_parameters()
    if hasattr(model, "rope_embeddings"):
        model.rope_embeddings.reset_parameters()
    model.train()

    n_params = sum(p.numel() for p in model.parameters())
    emb = margs.vocab_size * margs.dim
    out = 0 if margs.weight_tying else margs.vocab_size * margs.dim
    non_embed = n_params - emb - out
    fpt = get_num_flop_per_token(non_embed, margs.n_layers, margs.dim, seq_len)  # train fwd+bwd

    print(f"config={file_cfg.get('name','?')}  LLAMA(flat)  params={n_params:,}  "
          f"dim={margs.dim} L={margs.n_layers}  dtype={dtype}  attn_impl={attn_impl}")
    print(f"input: bsz={bsz} seq_len={seq_len} vocab={margs.vocab_size}")

    tokv = torch.randint(0, margs.vocab_size, (bsz, seq_len), device="cuda")
    tgt = torch.randint(0, margs.vocab_size, (bsz, seq_len), device="cuda")

    def fwd():  # training forward returns the CE loss directly (target given)
        import os as _os
        if _os.environ.get("NO_LOSS") == "1":
            return model(tokv, attn_impl=attn_impl)
        return model(tokv, target=tgt, attn_impl=attn_impl)

    # forward-only
    with torch.no_grad():
        for _ in range(warmup):
            fwd()
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(n_iters):
            fwd()
        e.record(); torch.cuda.synchronize()
        fwd_ms = s.elapsed_time(e) / n_iters

    # forward + backward
    try:
        for _ in range(warmup):
            fwd().backward(); model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(n_iters):
            fwd().backward(); model.zero_grad(set_to_none=True)
        e.record(); torch.cuda.synchronize()
        fwdbwd_ms = s.elapsed_time(e) / n_iters
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache(); fwdbwd_ms = None

    tokens = bsz * seq_len
    mem = torch.cuda.max_memory_allocated() / 1e9

    def line(name, ms, mult):
        if ms is None:
            print(f"  {name:<16}   OOM"); return
        tps = tokens * 1e3 / ms
        tfl = tps * fpt * mult / 1e12
        extra = f"   MFU={100*tfl/peak_tflops:5.1f}%" if peak_tflops else ""
        print(f"  {name:<16} {ms:8.3f} ms/iter   {tps:12,.0f} tok/s   {tfl:8.2f} TFLOP/s{extra}")

    print(f"\nflops_per_token (train) = {fpt:,.0f}")
    line("forward-only", fwd_ms, 1/3)
    line("fwd+bwd", fwdbwd_ms, 1.0)
    print(f"\n  >>> sec/one-forward = {fwd_ms/1e3:.5f} s  ({fwd_ms:.3f} ms, bsz={bsz} seq={seq_len})")
    print(f"  peak CUDA mem = {mem:.2f} GB")

    if json_out:
        import json, socket
        rec = {
            "model": label or "llama", "arch": "flat-llama",
            "host": socket.gethostname(), "gpu": torch.cuda.get_device_name(0),
            "config": file_cfg.get("name", "?"), "params": n_params,
            "dtype": str(dtype).replace("torch.", ""), "attn_impl": attn_impl,
            "bsz": bsz, "seq_len": seq_len, "vocab": margs.vocab_size,
            "n_iters": n_iters, "flops_per_token": fpt,
            "sec_per_forward": fwd_ms / 1e3, "fwd_ms": fwd_ms, "fwdbwd_ms": fwdbwd_ms,
            "fwd_tok_s": tokens * 1e3 / fwd_ms,
            "fwdbwd_tok_s": (tokens * 1e3 / fwdbwd_ms) if fwdbwd_ms else None,
            "fwd_tflops": (tokens * 1e3 / fwd_ms) * fpt * (1/3) / 1e12,
            "peak_tflops": peak_tflops, "peak_mem_gb": mem,
        }
        with open(json_out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"  wrote JSON -> {json_out}")


if __name__ == "__main__":
    main()
