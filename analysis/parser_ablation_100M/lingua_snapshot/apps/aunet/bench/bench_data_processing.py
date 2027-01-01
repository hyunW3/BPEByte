"""Isolate the cost of TRAINING DATA PROCESSING — especially `level_mask` construction.

Why this exists: `apps/aunet/train.py` logs `speed/data_load_time`, but because the whole
data pipeline runs in a *forked producer process* (`data/data.py:async_iterator`) feeding a
bounded `Queue`, that number is really *queue-wait*: ~0 when the producer keeps up, a spike
only when data processing is the throughput bottleneck. It does NOT tell you the CPU cost of
building `level_mask`. This script measures the pieces directly, outside the async loop.

Four sections (each independently useful; skip with flags):
  (1a) per-mask-path cost  — time RegexPool's level_mask builders on sampled real documents,
                             plus tokenizer.encode alone, to attribute the split in tokenize().
  (1b) producer throughput — drive the generator chain synchronously (async disabled) and
                             report batches/s + tokens/s: the ceiling the loader can feed a GPU.
  (1c) entropy GPU mask    — time entropy_level_mask_gpu (Option A) on synthetic batches; this
                             is the one mask path that sits on the training critical path (GPU).
  (1d) byteflow parse cost — for coding_rate (ByteFlow) configs the "parse" is MODEL-SIDE: boundaries
                             come from the first encoder's hidden states, so the parsing cost is the
                             first-encoder FORWARD plus the lossy coding-rate marginal + Top-K select
                             (coding_rate.py). Time both on synthetic GPU batches and report ms/KB.

Usage (run from the `lingua/` dir, same convention as `-m apps.aunet.train`):
    python -m apps.aunet.bench.bench_data_processing config=apps/aunet/configs/bpebyte_100M_v4_smoke.yaml
Optional dot-args (OmegaConf style, override anything in the config too):
    n_docs=1000 n_batches=100 seed=0 skip_producer=true skip_entropy=true skip_parse=true parse_bsz=8
"""

import json
import time
from pathlib import Path
from timeit import default_timer as timer

import numpy as np
from omegaconf import OmegaConf

from apps.aunet.data.data import (
    DataArgs,
    TRAIN_DATA_FILE_PATTERN,
    build_dataloader_from_args,
    init_dataloader_state_from_args,
    map_codepoint_to_byte,
)
from apps.aunet.data.regex_cutting import RegexPool
from lingua.tokenizer import build_tokenizer


# --------------------------------------------------------------------------- #
# small stats helpers
# --------------------------------------------------------------------------- #
def _summ(ms, sizes_kb=None):
    """Return a dict of ms percentiles (and ms/KB if sizes given)."""
    ms = np.asarray(ms, dtype=float)
    out = {
        "n": int(ms.size),
        "mean_ms": float(ms.mean()),
        "p50_ms": float(np.percentile(ms, 50)),
        "p90_ms": float(np.percentile(ms, 90)),
        "total_s": float(ms.sum() / 1e3),
    }
    if sizes_kb is not None:
        sizes_kb = np.asarray(sizes_kb, dtype=float)
        nz = sizes_kb > 0
        out["mean_ms_per_kb"] = float((ms[nz] / sizes_kb[nz]).mean()) if nz.any() else float("nan")
    return out


def _print_row(name, s):
    extra = f"  {s['mean_ms_per_kb']:.4f} ms/KB" if "mean_ms_per_kb" in s else ""
    print(f"  {name:<28} n={s['n']:<6} mean={s['mean_ms']:.4f} ms  "
          f"p50={s['p50_ms']:.4f}  p90={s['p90_ms']:.4f}  (Σ {s['total_s']:.2f}s){extra}")


# --------------------------------------------------------------------------- #
# doc sampling
# --------------------------------------------------------------------------- #
def sample_docs(data_args: DataArgs, n_docs: int):
    """Read up to n_docs raw texts from the first source's *.chunk.*.jsonl files."""
    src = next(iter(data_args.sources))
    src_dir = Path(data_args.root_dir) / src
    files = sorted(src_dir.glob(TRAIN_DATA_FILE_PATTERN))
    assert files, f"no {TRAIN_DATA_FILE_PATTERN} under {src_dir}"
    docs = []
    for fp in files:
        with open(fp) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                text = obj.get("text", obj.get("content"))
                if text:
                    docs.append(text)
                    if len(docs) >= n_docs:
                        return docs
    return docs


# --------------------------------------------------------------------------- #
# (1a) per-mask-path cost on real documents
# --------------------------------------------------------------------------- #
def bench_mask_paths(data_args: DataArgs, n_docs: int):
    print(f"\n=== (1a) level_mask construction cost  —  {n_docs} docs ===")
    tok = build_tokenizer(name=data_args.tokenizer.name, path=data_args.tokenizer.path)
    pool = RegexPool(data_args.regex)
    add_bos = int(data_args.add_bos)
    add_eos = int(data_args.add_eos)
    docs = sample_docs(data_args, n_docs)
    print(f"  loaded {len(docs)} docs; regex={data_args.regex}\n")

    sizes_kb = [len(d.encode("utf-8")) / 1024.0 for d in docs]

    # tokenizer.encode alone (this is the other half of tokenize())
    enc_ms = []
    for d in docs:
        t = timer(); tok.encode(d, add_bos=add_bos, add_eos=add_eos); enc_ms.append((timer() - t) * 1e3)
    _print_row("tokenizer.encode", _summ(enc_ms, sizes_kb))

    # Each level_mask builder that the current RegexPool can run. We attempt all of them
    # (guarded) so a single bpe* run can compare online/hybrid vs offline str_offset directly;
    # builders whose resources are absent for this config are reported as skipped.
    builders = {}

    def _offline(text):
        offsets, pool_level = pool.str_offset(text)
        pool_level = np.array(pool_level); offsets = np.array(offsets)
        mapping = map_codepoint_to_byte(text)
        lm = np.zeros(mapping[-1] + 1 + add_bos + add_eos, dtype=int)
        lm[mapping[offsets] + add_bos] = pool_level + 1
        lm[0] = pool_level.max() + 1
        return lm

    builders["str_offset(offline)"] = _offline
    if getattr(pool, "bpe_online", False):
        builders["online_levels_mask"] = lambda t: pool.online_levels_mask(t, add_bos, add_eos)
        if getattr(data_args.regex, "bpe_online_committed_view", False):
            builders["online_committed_patch_idx"] = lambda t: pool.online_committed_patch_idx(t, add_bos, add_eos)
    if getattr(pool, "bpe_hybrid", False):
        builders["hybrid_levels_mask"] = lambda t: pool.hybrid_levels_mask(t, add_bos, add_eos)

    for name, fn in builders.items():
        ms, ok = [], True
        # warm up lazy resources (byte_trie / distill / entropy) on the first doc, untimed
        try:
            fn(docs[0])
        except Exception as e:  # noqa: BLE001 — resource missing for this config
            print(f"  {name:<28} SKIPPED ({type(e).__name__}: {str(e)[:80]})")
            ok = False
        if not ok:
            continue
        for d in docs:
            t = timer(); fn(d); ms.append((timer() - t) * 1e3)
        _print_row(name, _summ(ms, sizes_kb))

    print("\n  note: str_offset(offline) is the leak-prone real-BPE reference (calls the bpe tokenizer's\n"
          "  offset API); online/hybrid/committed are the causal byte-trie / streaming builders.\n"
          "  Relative cost depends on the mode (e.g. greedy trie walk can be cheaper than offline BPE).")


# --------------------------------------------------------------------------- #
# (1b) end-to-end producer throughput (async disabled -> real work, not queue-wait)
# --------------------------------------------------------------------------- #
def bench_producer(data_args: DataArgs, n_batches: int, warmup: int = 5):
    print(f"\n=== (1b) synchronous producer throughput  —  {n_batches} batches (+{warmup} warmup) ===")
    da = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(data_args), {"load_async": False}))
    state = init_dataloader_state_from_args(da, rank=0, world_size=1)
    state["regex"] = da.regex  # train.py sets this on the prefetch state (data.py comment)

    ms, toks = [], 0
    # build_dataloader_from_args returns a context manager (async_iterator or the @contextmanager
    # build_dataloader); with load_async=False it yields the batch iterator directly (no queue).
    with build_dataloader_from_args(da, state=state) as data_it:
        for i in range(warmup + n_batches):
            t = timer()
            batch, *_ = next(data_it)   # (sample[:,0], sample[:,1], [committed,] state)
            dt = (timer() - t) * 1e3
            if i >= warmup:
                ms.append(dt)
                toks += int(batch.shape[0]) * int(batch.shape[1])  # bsz * seqlen (view axis is last)
    ms_arr = np.asarray(ms)
    total_s = ms_arr.sum() / 1e3
    print(f"  batch shape (bsz, seqlen, n_views) = {tuple(batch.shape)}")
    print(f"  ms/batch  mean={ms_arr.mean():.2f}  p50={np.percentile(ms_arr,50):.2f}  p90={np.percentile(ms_arr,90):.2f}")
    print(f"  batches/s = {n_batches/total_s:.2f}   tokens/s = {toks/total_s:,.0f}")
    print("  -> compare tokens/s against bench_model_forward fwd+bwd tokens/s: if producer < GPU, data starves it.")


# --------------------------------------------------------------------------- #
# (1c) entropy Option-A GPU mask cost (on the training critical path)
# --------------------------------------------------------------------------- #
def bench_entropy_gpu(data_args: DataArgs, seq_len: int, bsz: int, n_iters: int = 30, warmup: int = 5,
                      json_out: str = None, label: str = None):
    rx = data_args.regex
    if getattr(rx, "bpe_online_mode", None) != "entropy" or not getattr(rx, "entropy_model_path", None):
        print("\n=== (1c) entropy GPU mask: SKIPPED (config is not bpe_online_mode=entropy with a model path) ===")
        return
    import torch
    if not torch.cuda.is_available():
        print("\n=== (1c) entropy GPU mask: SKIPPED (no CUDA) ===")
        return
    from apps.aunet.data.entropy_patch import EntropyModel, entropy_level_mask_gpu
    edt = getattr(rx, "entropy_dtype", "fp16")
    print(f"\n=== (1c) entropy Option-A GPU mask  —  {n_iters} iters  bsz={bsz} seq={seq_len} dtype={edt} ===")
    em = EntropyModel(rx.entropy_model_path, device="cuda", dtype=edt)
    rule, theta = rx.entropy_rule, float(rx.entropy_theta)
    try:
        x = torch.randint(0, 256, (bsz, seq_len), dtype=torch.long, device="cuda")
        for _ in range(warmup):
            entropy_level_mask_gpu(em, x, rule, theta)
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(n_iters):
            entropy_level_mask_gpu(em, x, rule, theta)
        end.record(); torch.cuda.synchronize()
        ms = start.elapsed_time(end) / n_iters
        print(f"  ms/batch = {ms:.3f}   tokens/s = {bsz*seq_len*1e3/ms:,.0f}")
        print("  -> this cost IS folded into speed/data_load_time during entropy_gpu runs (train.py:437-440).")
        print(f"  >>> entropy-model sec/forward = {ms/1e3:.5f} s  ({ms:.3f} ms, bsz={bsz} seq={seq_len})")
        if json_out:
            import json, socket
            with open(json_out, "a") as f:
                f.write(json.dumps({
                    "model": label or "blt-entropy-model", "arch": "entropy-byte-LM",
                    "host": socket.gethostname(), "gpu": torch.cuda.get_device_name(0),
                    "bsz": bsz, "seq_len": seq_len, "entropy_fwd_ms": ms,
                    "entropy_sec_per_forward": ms / 1e3,
                }) + "\n")
            print(f"  wrote entropy JSON -> {json_out}")
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        print(f"  OOM at bsz={bsz} seq={seq_len} (need more free VRAM). Retry with a smaller "
              f"batch_size=<n> (overrides the config's train batch).")


# --------------------------------------------------------------------------- #
# (1d) byteflow coding-rate parse cost (encoder forward + lossy coding rate, GPU)
# --------------------------------------------------------------------------- #
def bench_byteflow_parse_gpu(model_args, seq_len: int, bsz: int, n_iters: int = 30, warmup: int = 5,
                             attn_impl: str = "fmha", json_out: str = None, label: str = None):
    """For a ByteFlow (coding_rate) config the boundaries are computed MODEL-SIDE, so the parsing
    cost is NOT a data-side regex/trie walk — it is the FIRST-ENCODER forward that produces the
    hidden states h, plus the lossy coding-rate marginal + Top-K selection over h. This mirrors
    hierarchical.py:585-593 exactly (embed -> encoders[0] -> coding_rate) and times the two pieces
    separately, then reports the sum as the parse cost in ms/KB (bytes tokenizer -> 1 token = 1 byte,
    so KB = bsz*seq_len/1024 of processed source text, directly comparable to (1a)'s ms/KB)."""
    cr = getattr(model_args, "coding_rate", None)
    if cr is None or not getattr(cr, "enabled", False):
        print("\n=== (1d) byteflow parse cost: SKIPPED (config has no coding_rate.enabled — not a ByteFlow run) ===")
        return
    import torch
    if not torch.cuda.is_available():
        print("\n=== (1d) byteflow parse cost: SKIPPED (no CUDA) ===")
        return
    # Mirror bench_model_forward / train.py: disable xformers' FA3 (Hopper) dispatch so fmha uses a
    # kernel that has an image on this device (FA3 raises "no kernel image ... for this device" on
    # non-Hopper GPUs). Harmless where FA3 never dispatches; guarded for older xformers.
    try:
        from xformers.ops.fmha.dispatch import _set_use_fa3 as _xfmr_set_use_fa3
        _xfmr_set_use_fa3(False)
    except Exception:
        pass
    from apps.aunet.hierarchical import HierarchicalTransformer

    print(f"\n=== (1d) byteflow parse cost (encoder fwd + coding rate)  —  {n_iters} iters  "
          f"bsz={bsz} seq={seq_len}  mode={cr.mode} ===")
    # max_seqlens[0] MUST equal the actual input length (the up()/position buffers are sized to it,
    # exactly as bench_model_forward / validate_train_args require).
    model_args.max_seqlens[0] = seq_len
    torch.manual_seed(getattr(model_args, "seed", 0))
    model = HierarchicalTransformer(model_args).to("cuda").to(torch.bfloat16)
    model.init_weights()
    model.eval()
    assert model.coding_rate is not None and len(model.encoders) == 1, (
        "coding_rate parse benchmark expects a single-level (2-stage) ByteFlow hierarchy"
    )
    enc0 = model.encoders[0]
    nb_levels = len(model.encoders)

    import inspect
    fwd_kwargs = {"attn_impl": attn_impl} if "attn_impl" in inspect.signature(enc0.forward).parameters else {}
    model_kwargs = {"attn_impl": attn_impl} if "attn_impl" in inspect.signature(model.forward).parameters else {}

    try:
        tokens = torch.randint(0, model_args.vocab_size, (bsz, seq_len), device="cuda")
        # Full-forward inputs, mirroring bench_model_forward / train.py. level_mask is a required arg
        # but is IGNORED for coding_rate configs (overwritten model-side), so zeros is fine.
        level_mask = torch.zeros(bsz, seq_len, dtype=torch.long, device="cuda")
        target = torch.randint(0, model_args.vocab_size, (bsz, seq_len), device="cuda")
        target_level_mask = torch.zeros_like(level_mask)

        @torch.no_grad()
        def _encoder_forward():
            # embed + first-encoder forward -> hidden states h (hierarchical.py:585, 592)
            return enc0(model.tok_embeddings(tokens), **fwd_kwargs)

        @torch.no_grad()
        def _coding_rate(h):
            # lossy coding-rate marginal + Top-K selection -> level_mask (hierarchical.py:593)
            return model.coding_rate(h, nb_levels=nb_levels)

        @torch.no_grad()
        def _full_forward():
            # the whole HierarchicalTransformer forward: phase-1 parse (encoder0 + coding rate) THEN
            # phase-2 the rest (trunk + decoders + vocab). enc0_out is reused, so parse is not re-run.
            return model(tokens, level_mask, target, target_level_mask, **model_kwargs)

        for _ in range(warmup):
            _coding_rate(_encoder_forward())
            _full_forward()
        torch.cuda.synchronize()

        def _time(fn):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(n_iters):
                fn()
            end.record(); torch.cuda.synchronize()
            return start.elapsed_time(end) / n_iters

        # Time the encoder forward alone; time the whole parse (fwd+coding rate); coding rate = diff.
        # (Timing coding_rate alone would need a cached h whose alloc perturbs the scan; the diff is
        # the clean isolate, same trick bench_model_forward uses for backward = fwdbwd − forward.)
        enc_ms = _time(lambda: _encoder_forward())
        parse_ms = _time(lambda: _coding_rate(_encoder_forward()))
        cr_ms = parse_ms - enc_ms
        # Full model forward = parse (phase 1) + the rest (phase 2). The parse runs INSIDE it, so
        # forward_ms (the non-parse phase) = full_forward − parse, and the two sum back to full_forward.
        total_ms = _time(lambda: _full_forward())         # = parse_ms + forward_ms (no double count)
        forward_ms = total_ms - parse_ms

        kb = bsz * seq_len / 1024.0            # bytes tokenizer: 1 token = 1 byte of source text
        toks = bsz * seq_len
        tps = toks * 1e3 / total_ms           # throughput/s = tokens / (parse_time + forward_time)
        print(f"  encoder forward     {enc_ms:8.3f} ms/batch   {enc_ms / kb:.4f} ms/KB")
        print(f"  coding-rate calc    {cr_ms:8.3f} ms/batch   {cr_ms / kb:.4f} ms/KB   ({cr.mode})")
        print(f"  parse (fwd + CR)    {parse_ms:8.3f} ms/batch   {parse_ms / kb:.4f} ms/KB")
        print(f"  forward (rest)      {forward_ms:8.3f} ms/batch   {forward_ms / kb:.4f} ms/KB")
        print(f"  parse + forward     {total_ms:8.3f} ms/batch   {total_ms / kb:.4f} ms/KB")
        print(f"  >>> TPS (parse + forward) = {tps:,.0f} tokens/s   "
              f"(parse = {100 * parse_ms / total_ms:.1f}% of the forward)")
        print("  -> ByteFlow parse runs on the GPU critical path (hierarchical.py:592-593), so it is a\n"
              "     phase of the forward: parse + forward = the full model forward, TPS = tokens / that.")
        if json_out:
            import json, socket
            with open(json_out, "a") as f:
                f.write(json.dumps({
                    "model": label or "byteflow", "arch": "coding-rate-chunker",
                    "host": socket.gethostname(), "gpu": torch.cuda.get_device_name(0),
                    "mode": cr.mode, "bsz": bsz, "seq_len": seq_len,
                    "encoder_fwd_ms": enc_ms, "coding_rate_ms": cr_ms, "parse_ms": parse_ms,
                    "forward_ms": forward_ms, "total_ms": total_ms,
                    "parse_ms_per_kb": parse_ms / kb, "total_ms_per_kb": total_ms / kb,
                    "tps": tps,
                }) + "\n")
            print(f"  wrote byteflow-parse JSON -> {json_out}")
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        print(f"  OOM at bsz={bsz} seq={seq_len}. Retry with a smaller parse_bsz=<n>.")


def main():
    cli = OmegaConf.from_cli()
    file_cfg = OmegaConf.load(cli.config)
    del cli.config
    n_docs = int(cli.pop("n_docs", 500))
    n_batches = int(cli.pop("n_batches", 50))
    seed = int(cli.pop("seed", 42))
    skip_mask = bool(cli.pop("skip_mask", False))
    skip_producer = bool(cli.pop("skip_producer", False))
    skip_entropy = bool(cli.pop("skip_entropy", False))
    skip_parse = bool(cli.pop("skip_parse", False))       # (1d) byteflow coding-rate parse cost
    parse_bsz = int(cli.pop("parse_bsz", 0)) or None      # override the (1d) GPU batch (config bsz can OOM)
    n_iters = int(cli.pop("n_iters", 30))                 # GPU timing iters for (1c)/(1d)
    warmup = int(cli.pop("warmup", 5))
    json_out = str(cli.pop("json_out", "")) or None  # for the entropy-forward / byteflow-parse record
    label = str(cli.pop("label", "")) or None
    np.random.seed(seed)

    # Load just DataArgs (we don't need the full TrainArgs for data-side work).
    default_da = OmegaConf.structured(DataArgs())
    da = OmegaConf.merge(default_da, file_cfg.get("data", {}), cli)
    data_args: DataArgs = OmegaConf.to_object(da)

    print(f"config = {file_cfg.get('name', '?')}   tokenizer = {data_args.tokenizer.name}")
    if not skip_mask:
        bench_mask_paths(data_args, n_docs)
    if not skip_producer:
        bench_producer(data_args, n_batches)
    if not skip_entropy:
        bench_entropy_gpu(data_args, seq_len=data_args.seq_len, bsz=data_args.batch_size,
                          n_iters=n_iters, warmup=warmup, json_out=json_out, label=label)
    if not skip_parse:
        # ByteFlow parse is model-side (coding_rate lives in the model args), so load HierarchicalArgs
        # too. resolve vocab_size / patch_read_delay the same way validate_train_args does at train time.
        # The coding_rate.enabled gate lives inside bench_byteflow_parse_gpu so it prints WHY it skips.
        from apps.aunet.hierarchical import HierarchicalArgs
        model_args = OmegaConf.to_object(
            OmegaConf.merge(OmegaConf.structured(HierarchicalArgs()), file_cfg.get("model", {}))
        )
        tok = build_tokenizer(name=data_args.tokenizer.name, path=data_args.tokenizer.path)
        if model_args.vocab_size < 0:
            model_args.vocab_size = tok.n_words
        if getattr(model_args, "patch_read_delay", 0) is None:
            model_args.patch_read_delay = 0
        bench_byteflow_parse_gpu(model_args, seq_len=data_args.seq_len,
                                 bsz=parse_bsz or data_args.batch_size,
                                 n_iters=n_iters, warmup=warmup,
                                 json_out=json_out, label=label or file_cfg.get("name"))


if __name__ == "__main__":
    main()
