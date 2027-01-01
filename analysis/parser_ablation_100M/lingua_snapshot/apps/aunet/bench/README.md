# Training-efficiency benchmarks

Isolate the two costs the in-loop `speed/*` metrics can't separate:

- `speed/data_load_time` = **queue-wait** (the pipeline runs in a forked producer process,
  `data/data.py:async_iterator`), not the CPU cost of building `level_mask`.
- `speed/curr_iter_time` = forward **+** backward **+** optimizer step, not forward alone.

Run everything from the `lingua/` directory (same convention as `-m apps.aunet.train`).

## 1. Data processing / `level_mask`
```bash
python -m apps.aunet.bench.bench_data_processing \
    config=apps/aunet/configs/bpebyte_100M_v4_smoke.yaml n_docs=1000 n_batches=100
```
- **(1a)** per-doc cost of `tokenizer.encode` vs each `RegexPool` mask builder
  (`str_offset` offline, `online_levels_mask`, `hybrid_levels_mask`, `online_committed_patch_idx`).
- **(1b)** synchronous producer throughput (tokens/s the loader can feed) — async disabled so
  the number is real work, not queue-wait.
- **(1c)** entropy Option-A GPU mask cost (`entropy_level_mask_gpu`), only for `bpe_online_mode=entropy`.
- **(1d)** ByteFlow parse cost (`coding_rate.enabled` configs only): boundaries are model-side, so the
  parse cost is the **first-encoder forward + lossy coding-rate marginal + Top-K select** (not a data-side
  regex/trie walk). Times both pieces on synthetic GPU batches and reports `ms/KB` (bytes tokenizer, so
  KB = bytes of source text) — directly comparable to (1a)'s per-mask-path ms/KB. The parse runs *inside*
  the model forward, so it also reports **TPS = tokens / (parse_time + forward_time)** — the full-forward
  throughput, decomposed into the parse phase and the rest (the two sum to the full forward, no double count).

Flags: `skip_producer=true`, `skip_entropy=true`, `skip_parse=true`, `parse_bsz=<n>` (shrink the (1d)
GPU batch if the config's train batch OOMs), `seed=`.

## 2. Model forward (isolated) + MFU
```bash
python -m apps.aunet.bench.bench_model_forward \
    config=apps/aunet/configs/bpebyte_100M_v4_smoke.yaml bsz=8 seq_len=4096 peak_tflops=989
```
Reports forward-only, estimated backward, and fwd+bwd in ms/iter, tokens/s, TFLOP/s, and MFU
(if `peak_tflops` given, e.g. B200≈2250, H100≈989, A100≈312). Flags: `n_iters=`, `warmup=`,
`attn_impl=fmha|sdpa`, `dtype=bf16|fp32`.

**Bottleneck read:** compare (1b) producer tokens/s vs the fwd+bwd tokens/s here. If producer ≤ GPU,
data processing starves the GPU — corroborate with a nonzero `speed/data_load_time` in a live run.

## 3. Op-level forward breakdown (no new code)
The lingua profiler is already wired. In a run's yaml:
```yaml
profiling: { run: true, profile_warmup: 100, profile_steps: 2 }
```
emits a `torch.profiler` trace (`with_flops`, `record_shapes`, `profile_memory`) to wandb / the
dump dir — per-op forward breakdown (embeddings, per-level `CausalTransformer`,
`SimpleTransition.down/up`, `get_pool_mask`, vocab). Keep it off in normal runs;
don't overlap `profile_steps` with `probe_freq` (train.py asserts).
```
