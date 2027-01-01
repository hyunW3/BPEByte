"""Isolate the cost of the AU-Net MODEL FORWARD (and forward+backward), separately from data.

Why this exists: `apps/aunet/train.py`'s `speed/curr_iter_time` (CUDA events, lines 452-554)
wraps forward + backward + grad-clip + optimizer step together, so forward alone is not
separable from a live run. This builds the exact training model — `HierarchicalTransformer`
(hierarchical.py) — on ONE GPU with synthetic inputs of the target shape and times:
    - forward-only        (torch.no_grad, mirrors hierarchical.py:forward)
    - forward + backward  (fwd + loss.backward, the real training compute)
and reports ms/iter, tokens/s, and achieved TFLOP/s via the same `model.flops_per_token()`
used for the run's `speed/FLOPS` (train.py:582). Pass `peak_tflops=<n>` to also get MFU.

We build the model directly on cuda (no FSDP/DTensor sharding) so a single process measures
raw per-GPU forward cost; that is the per-GPU compute the FSDP path also runs.

Usage (from the `lingua/` dir):
    python -m apps.aunet.bench.bench_model_forward config=apps/aunet/configs/bpebyte_100M_v4_smoke.yaml
Optional dot-args:
    bsz=8 seq_len=4096 n_iters=30 warmup=5 attn_impl=fmha peak_tflops=989 dtype=bf16
(attn_impl: "fmha" = training path (xformers); "sdpa" = portable eager. Defaults from config.)
"""

from omegaconf import OmegaConf

import torch
# Mirror apps/aunet/train.py: disable xformers' FA3 (Hopper) dispatch so fmha uses the kernel
# that actually has a Blackwell/B200 image (FA3 raises "no kernel image ... for this device").
# Harmless on Ampere (A100/A5000, which never dispatch FA3); guarded for older xformers.
try:
    from xformers.ops.fmha.dispatch import _set_use_fa3 as _xfmr_set_use_fa3
    _xfmr_set_use_fa3(False)
except Exception:
    pass

from apps.aunet.hierarchical import HierarchicalArgs, HierarchicalTransformer
from apps.aunet.data.data import DataArgs
from lingua.tokenizer import build_tokenizer


_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def make_level_mask(bsz, seq, nb_levels, device):
    """Synthetic integer level_mask with a realistic, decreasing boundary density per level.
    A value v means the position passes v pooling levels (get_pool_mask uses `level_mask > i`).
    ~1/4 of positions are a level-1 boundary (BPEByte avg ~4-5 bytes/patch); each further level
    is rarer. get_pool_mask(force_first=True) forces position 0 and caps at each max_seqlen."""
    u = torch.rand(bsz, seq, device=device)
    thresholds = [0.25, 0.06, 0.02, 0.01][:nb_levels]  # a_1 > a_2 > ... (nested)
    lm = torch.zeros(bsz, seq, dtype=torch.long, device=device)
    for a in thresholds:
        lm += (u < a).long()
    return lm


@torch.no_grad()
def _time_forward(model, inputs, n_iters, warmup, fwd_kwargs):
    for _ in range(warmup):
        model(*inputs, **fwd_kwargs)
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(n_iters):
        model(*inputs, **fwd_kwargs)
    end.record(); torch.cuda.synchronize()
    return start.elapsed_time(end) / n_iters


def _time_fwd_bwd(model, inputs, lambda_level, n_iters, warmup, fwd_kwargs):
    def step():
        # forward returns (loss, mask_loss, nb_toks) on `main` and (loss, mask_loss, nb_toks, ...)
        # on some older checkouts — index the first two so both arities work.
        out = model(*inputs, **fwd_kwargs)
        ce, mask_loss = out[0], out[1]
        loss = ce if mask_loss is None else ce + lambda_level * mask_loss
        loss.backward()
        model.zero_grad(set_to_none=True)
    for _ in range(warmup):
        step()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(n_iters):
        step()
    end.record(); torch.cuda.synchronize()
    return start.elapsed_time(end) / n_iters


def main():
    assert torch.cuda.is_available(), "this benchmark needs a GPU"
    cli = OmegaConf.from_cli()
    file_cfg = OmegaConf.load(cli.config)
    del cli.config
    bsz = int(cli.pop("bsz", 0)) or None
    seq_len = int(cli.pop("seq_len", 0)) or None
    n_iters = int(cli.pop("n_iters", 30))
    warmup = int(cli.pop("warmup", 5))
    attn_impl = str(cli.pop("attn_impl", "")) or None
    peak_tflops = float(cli.pop("peak_tflops", 0.0)) or None
    dtype_override = str(cli.pop("dtype", "")) or None
    json_out = str(cli.pop("json_out", "")) or None  # append one JSON record per run (jsonl)
    label = str(cli.pop("label", "")) or None         # family tag for the comparison table
    real_text = str(cli.pop("real_text", "")) or None  # jsonl of {"text":...}; build the REAL
                                                        # per-byte level_mask instead of synthetic
    bpe_tok = str(cli.pop("bpe_tok", "")) or None       # override config's absolute bpe_tokenizer_path
                                                        # (BPEByte's byte trie) for a portable host

    # --- resolve model + data args exactly as train.py's config path does ---
    model_args: HierarchicalArgs = OmegaConf.to_object(
        OmegaConf.merge(OmegaConf.structured(HierarchicalArgs()), file_cfg.get("model", {}), cli)
    )
    data_args: DataArgs = OmegaConf.to_object(
        OmegaConf.merge(OmegaConf.structured(DataArgs()), file_cfg.get("data", {}))
    )
    dist_cfg = file_cfg.get("distributed", {})
    dtype = _DTYPES[dtype_override or dist_cfg.get("model_dtype", "bf16")]
    if attn_impl is None:
        attn_impl = "fmha" if bool(dist_cfg.get("compile", False)) else "fmha"  # train default

    # validate_train_args side effects we depend on:
    tok = build_tokenizer(data_args.tokenizer.name, data_args.tokenizer.path)
    if model_args.vocab_size < 0:
        model_args.vocab_size = tok.n_words
    if getattr(model_args, "patch_read_delay", 0) is None:
        model_args.patch_read_delay = 0

    bsz = bsz or data_args.batch_size
    seq_len = seq_len or data_args.seq_len
    # MaxSumMask.forward (hierarchical.py:282) does mask.squeeze(), which collapses the batch dim
    # when bsz==1 and crashes the pooling path. Training always uses bsz>=2; require it here too.
    assert bsz >= 2, "use bsz>=2 (the pooling path's squeeze() assumes a batch dim)"
    # The level-0 max_seqlen MUST equal the actual input length (training guarantees this via
    # validate_train_args: max_seqlens[0] <- data.seq_len). The up()/position buffers are sized to
    # it, so a mismatch crashes. Track the benchmark's seq_len exactly.
    model_args.max_seqlens[0] = seq_len

    torch.manual_seed(model_args.seed)
    model = HierarchicalTransformer(model_args).to("cuda").to(dtype)
    model.init_weights()
    model.train()
    nb_levels = len(model.encoders)
    n_params = sum(p.numel() for p in model.parameters())

    # Older repo checkouts (e.g. gpu-node's AUNet_eval master) have a forward() without attn_impl;
    # only pass it when the signature accepts it so the benchmark is portable across versions.
    import inspect
    if "attn_impl" in inspect.signature(model.forward).parameters:
        fwd_kwargs = {"attn_impl": attn_impl}
    else:
        fwd_kwargs = {}
        attn_impl = "default(no-attn_impl-arg)"

    print(f"config={file_cfg.get('name','?')}  params={n_params:,}  levels={nb_levels}  "
          f"dtype={dtype}  attn_impl={attn_impl}")
    print(f"input: bsz={bsz}  seq_len={seq_len}  vocab={model_args.vocab_size}  "
          f"max_seqlens={model_args.max_seqlens}")

    # --- batch: REAL DCLM text (real_text=<jsonl>) or synthetic (default) ---
    compression = None
    if real_text:
        # The REAL per-byte level_mask from this config's boundary scheme (whitespace pooling for
        # AU-Net, online BPE-root patching for BPEByte) — the same RegexPool the data loader uses
        # (data.py:231). This is what makes the forward's trunk-position count (compression) real,
        # instead of the synthetic ~4x density in make_level_mask.
        from apps.aunet.data.regex_cutting import RegexPool
        import json as _json, os as _os
        # BPEByte configs pin an absolute bpe_tokenizer_path from the training host; repoint it to a
        # local tokenizer (bpe_tok=, else AUNET_TOK) so the byte trie builds on this machine.
        _bt = bpe_tok or _os.environ.get("AUNET_TOK")
        if _bt and getattr(data_args.regex, "bpe_tokenizer_path", None):
            data_args.regex.bpe_tokenizer_path = _bt
        pool = RegexPool(data_args.regex)
        _wins = [_json.loads(l)["text"] for l in open(real_text)]
        _big = ("\n".join(_wins)).encode("utf-8")
        _tok, _lm = [], []
        for i in range(bsz):
            b = list(_big[i * seq_len:(i + 1) * seq_len])
            if len(b) < seq_len:
                b = (b * (seq_len // max(1, len(b)) + 1))[:seq_len]
            m = pool.get_levels_mask(b)
            m = m.tolist() if torch.is_tensor(m) else list(m)
            _tok.append([min(int(x), model_args.vocab_size - 1) for x in b])
            _lm.append([int(x) for x in m][:seq_len])
        input_ids = torch.tensor(_tok, dtype=torch.long, device="cuda")
        level_mask = torch.tensor(_lm, dtype=torch.long, device="cuda")
        _pos = (level_mask > 0).float().sum(1).mean().item()
        compression = seq_len / max(1.0, _pos)
        print(f"REAL text ({real_text}): mean trunk positions {_pos:.0f}/{seq_len} "
              f"(compression {compression:.2f}x)")
    else:
        input_ids = torch.randint(0, model_args.vocab_size, (bsz, seq_len), device="cuda")
        level_mask = make_level_mask(bsz, seq_len, nb_levels, "cuda")
    labels = torch.randint(0, model_args.vocab_size, (bsz, seq_len), device="cuda")
    labels_level_mask = torch.zeros_like(level_mask)
    labels_level_mask[:, :-1] = level_mask[:, 1:]
    # committed_patch_idx stays None (only used by committed-view configs).
    inputs = (input_ids, level_mask, labels, labels_level_mask)

    tokens = bsz * seq_len
    fpt = model.flops_per_token()

    # Forward-only is the headline ("sec/one-forward"); measure it first so a memory-limited GPU
    # (e.g. A5000 24GB) that OOMs on the heavier fwd+bwd pass still records the forward number.
    fwd_ms = _time_forward(model, inputs, n_iters, warmup, fwd_kwargs)
    try:
        fwdbwd_ms = _time_fwd_bwd(model, inputs, model_args.lambda_level, n_iters, warmup, fwd_kwargs)
        bwd_ms = fwdbwd_ms - fwd_ms
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        fwdbwd_ms = bwd_ms = None
        print("  (fwd+bwd skipped: OOM at this batch size — forward-only still recorded)")

    def report(name, ms, flop_mult):
        if ms is None:
            print(f"  {name:<16}   OOM")
            return
        tps = tokens * 1e3 / ms
        # flops_per_token() counts the full train (fwd+bwd, 6*params) cost; scale forward-only ~1/3.
        achieved_tflops = tps * fpt * flop_mult / 1e12
        line = f"  {name:<16} {ms:8.3f} ms/iter   {tps:12,.0f} tok/s   {achieved_tflops:8.2f} TFLOP/s"
        if peak_tflops:
            line += f"   MFU={100*achieved_tflops/peak_tflops:5.1f}%"
        print(line)

    print(f"\nflops_per_token (train, fwd+bwd) = {fpt:,.0f}")
    report("forward-only", fwd_ms, 1.0 / 3.0)
    report("backward(~)", bwd_ms, 2.0 / 3.0)
    report("fwd+bwd", fwdbwd_ms, 1.0)
    print(f"\n  >>> sec/one-forward = {fwd_ms/1e3:.5f} s  ({fwd_ms:.3f} ms, forward-only, "
          f"bsz={bsz} seq={seq_len})")
    print("\n  cross-check: fwd+bwd tok/s should be the same order as speed/wps in the run's "
          "metrics.jsonl.\n  (backward is estimated as fwd+bwd − forward-only; TFLOP/s splits the "
          "6·params train cost 1/3 fwd, 2/3 bwd.)\n  NOTE: this model is NOT torch.compile'd — real "
          "runs use distributed.compile=true, so live MFU is higher.\n  Run on an idle GPU for "
          "meaningful MFU (a contended GPU inflates ms/iter).")
    if not peak_tflops:
        print("  pass peak_tflops=<gpu_bf16_peak> (e.g. B200≈2250, H100≈989, A100≈312) for MFU.")

    mem = torch.cuda.max_memory_allocated() / 1e9
    print(f"  peak CUDA mem (fwd+bwd) = {mem:.2f} GB")

    if json_out:
        import json, socket
        rec = {
            "model": label or file_cfg.get("name", "?"),
            "arch": "hierarchical-aunet",
            "host": socket.gethostname(),
            "gpu": torch.cuda.get_device_name(0),
            "config": file_cfg.get("name", "?"),
            "params": n_params,
            "levels": nb_levels,
            "dtype": str(dtype).replace("torch.", ""),
            "attn_impl": attn_impl,
            "bsz": bsz,
            "seq_len": seq_len,
            "vocab": model_args.vocab_size,
            "real_text": real_text,
            "compression": compression,
            "kb_per_fwd": bsz * seq_len / 1024.0,
            "ms_per_kb": fwd_ms / (bsz * seq_len / 1024.0),
            "n_iters": n_iters,
            "warmup": warmup,
            "flops_per_token": fpt,
            "sec_per_forward": fwd_ms / 1e3,
            "fwd_ms": fwd_ms,
            "bwd_ms": bwd_ms,
            "fwdbwd_ms": fwdbwd_ms,
            "fwd_tok_s": tokens * 1e3 / fwd_ms,
            "fwdbwd_tok_s": (tokens * 1e3 / fwdbwd_ms) if fwdbwd_ms else None,
            "fwd_tflops": (tokens * 1e3 / fwd_ms) * fpt * (1.0 / 3.0) / 1e12,
            "fwdbwd_tflops": ((tokens * 1e3 / fwdbwd_ms) * fpt / 1e12) if fwdbwd_ms else None,
            "peak_tflops": peak_tflops,
            "peak_mem_gb": mem,
        }
        with open(json_out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"  wrote JSON record -> {json_out}")


if __name__ == "__main__":
    main()
