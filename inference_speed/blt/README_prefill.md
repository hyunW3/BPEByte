# BLT-1B optimization headroom (2026-10-09)

gpu-node RTX A5000 GPU 2, exclusive. Official `facebookresearch/blt` code and public weights; threshold 1.335 (public value), bf16, xformers 512 B local window, per-row entropy. The protocol is the same as `../scripts/bench_ext_blt.py`.

## Conclusion

| | Public code (paper) | Optimized (measured / estimated) | BPEByte | H-Net |
|---|---:|---:|---:|---:|
| prefill ms/KiB | 44.0 (paper 44.8 ± 0.2) | **~23.7** (measured compile + estimated padding removal) | 10.9 | 13.7 |
| decode ms/byte | 152 (paper 147.8 ± 1.1) | 4.07 with the KV-cached decoder (README_kvcache.md) | 2.23 | 1.99 |

- The headroom is large: prefill can shrink ~1.9x, decode up to ~25x.
- Even after optimization, BLT is ~2.2x BPEByte in prefill and ~2.7x in decode. Unlike H-Net, much of the gap is architectural:
  - a separate entropy model (100M, 14 layers) runs for every byte;
  - the local decoder is heavy, 9 layers (158M, d=1024); BPEByte's local stacks are 3+3 layers, d=512;
  - patches are short (3.64 B vs 4.40 B), so there are more global positions.

## Prefill breakdown (18×4,096 B, CUDA events)

| component | ms | % |
|---|---:|---:|
| entropy model (99.5M, 14 layers, d=768, byte resolution) | 497.7 | 15.6 |
| local encoder (19.4M, 1 layer + patch-query cross-attn) | 83.4 | 2.6 |
| **global Transformer** (1,285M, 25 layers, d=2048) | **1,877.3** | **58.8** |
| local decoder (157.9M, 9 layers + cross-attn, byte resolution) | 705.2 | 22.1 |
| hash embeddings, patch ids, cross-attn masks, etc. | 32.3 | 1.0 |
| Total | 3,167.7 (44.0 ms/KiB) | |

- By kernel type: GEMM 1,670, elementwise/reduce 1,121, copy 230, attention 182 ms. Unfused elementwise ops reach 2/3 of GEMM time (fp32 RMSNorm, RoPE, etc.).
- **Padding:** the global input is padded per row to the batch max patch count. Rows average 1,125 patches but the max is 1,928 (one row), so **43% of the padded length 1,984 is padding**.

### Optimization experiments

| Setting | ms | ms/KiB | Notes |
|---|---:|---:|---|
| eager (public) | 3,129 | 43.5 | |
| + compile: entropy model | 2,983 | 41.4 | identical logits; small gain |
| + compile: global | 2,529 | 35.1 | argmax 99.7% |
| + compile: local encoder | 2,514 | 34.9 | |
| + compile: local decoder | 2,341 | 32.5 | argmax 99.7% |
| global alone: padded 18×1,984 → mean length 18×1,125 | eager 1,845 → 1,040 / compile 1,425 → 788 | | approximation of packing (same linear FLOPs) |
| **full compile + no global padding (estimate)** | **~1,704** | **~23.7** | 2,341 − (1,425 − 788) |

- Padding removal was not actually implemented. Packing the global model would also require changing the cross-attn masks of the local encoder/decoder, so the value above is an approximation measured on the global model alone.

## Decode breakdown (public path: no cache, full prefix recomputed every byte)

| component | ms/byte |
|---|---:|
| entropy model (full prefix) | 29.8 |
| global Transformer | 72.6 |
| local decoder | 36.9 |
| local encoder + masks, hashing, etc. | 12.3 |
| Total | 152.1 (GPU busy 143.6, 2,352 kernels/byte) |

- Unlike H-Net, **the GPU is busy throughout**, so launch optimization (CUDA graph) barely helps. The cause is the missing cached decoder: the whole 3.8 KB is recomputed for every byte.
- **Lower bound for a cached decoder** (`blt_headroom.py`, GPU kernel time of running each network on a single position, excluding cached attention):
  - entropy 1.61 + local encoder/decoder 2.50 ms/byte
  - global 7.02 ms/patch ÷ 3.64 B = 1.93 ms/byte
  - total **~6.0 ms/byte**
- Implementation difficulty: the local encoder uses cross-attn with patches as queries, so the patch representation changes every time a byte enters the patch. The entropy model, local encoder/decoder and global model each need a KV cache. This requires writing a new decoder, beyond merely wrapping public modules in graphs as for H-Net.

## Files

| File | Contents |
|---|---|
| `profile_blt_components.py`, `components.json`, `components.log` | prefill/decode component breakdown (main setting) |
| `blt_headroom.py`, `headroom.json` | padding statistics, cached-decode lower bound, per-stage compile |
| `blt_global_pad.py`, `global_pad.json` | global Transformer padded vs. mean length (eager/compile) |

(JSON/log raw results not included.)

Run: `CUDA_VISIBLE_DEVICES=2 PYTHONPATH=$X/extra_site:$X/blt_official HF_HUB_OFFLINE=1 /path/to/workspace/venvs/vllm011/bin/python <script> OUT=...` (`X=/path/to/workspace/AUNet/runs/ext_ci`)

---

# Addendum: actual prefill optimization and KV-cache availability (2026-10-09, evening)

## KV cache: the official code has none for BLT

Upstream HEAD (9774ed4) is identical to our copy.
- `KVCache` in `bytelatent/generate.py` is for the plain Transformer generator (`PackedCausalTransformerGenerator`), as is the `kv_cache` hook of the `base_transformer` Attention. It can only be attached to simple LMs such as the entropy model.
- The `cache` argument of `GlobalTransformer.forward` is accepted and returned unchanged; it is never used.
- The local encoder/decoder and cross-attn have no cache.
- The BLT generation path is `hf.py` → `generate_blt.generate_nocache`, which reruns the entropy model and the full forward for every byte.

## Prefill optimization (`blt_prefill_opt.py`, `prefill_opt.json`, GPU 2, warmup 8 + 30)

The official code is unchanged; only the execution strategy differs.
1. `torch.compile(dynamic=True)` is applied to each Transformer block of the entropy model, global model and local encoder/decoder.
2. The entropy model runs once over all 18 rows; rows are then sorted by patch count and similar rows are grouped for the forward. `auto` grouping starts a new group when a row has more than 10% more patches than the group's first row. Each row's computation is unchanged; only global padding is reduced.

| Setting | ms | ms/KiB | argmax agreement vs. paper path |
|---|---:|---:|---:|
| eager, 18 rows in one batch (paper path) | 3,168 | 44.0 | 99.76% (rerun of the same setting) |
| eager, groups of 3 rows | 2,506 | 34.8 | 99.73% |
| eager, auto groups | 2,401 | 33.3 | 99.73% |
| compile, 18 rows in one batch | 2,336 | 32.5 | 99.54% |
| compile, groups of 3 rows | 1,820 | 25.3 | 99.53% |
| **compile, auto groups** | **1,738** | **24.1** | 99.53% |

- Rerunning the identical setting gives 99.76% argmax agreement (max|Δ| 1.16): the official BLT path itself varies slightly between runs. The deviation from grouped execution is within this range. The 99.5% of the compile path is due to bf16 fusion differences.
- The remaining time is in the entropy model, the local decoder (9 layers at byte resolution) and the global model (many positions at 3.64 B/patch). All are architectural costs, so 24.1 ms/KiB is ~2.2x BPEByte (10.9) and ~1.8x H-Net (13.7).
