# H-Net per-component latency breakdown: why it is slower than BPEByte

2026-10-09 · gpu-node RTX A5000 GPU 0, exclusive (0 compute apps before and after measurement) · public H-Net 1-stage / 2-stage XL, bf16.
Inputs and protocol are the same as `../scripts/bench_ext_hnet.py`: prefill 9×8,192 B of real DCLM (72 KiB), warmup 8 + 30 runs;
decode bs1, BOS + 3,839 B prompt, teacher-forced 256 steps × 3 prompts. Same GPU type as the paper numbers (gpu-node A5000), but
a different server, so absolute values vary by ±5% (1-stage prefill: paper 1,114 ms → here 1,148–1,188 ms).

## Conclusion

The gap in the paper table (prefill 15.5 vs 11.0 ms/KiB, decode 9.78 vs 2.22 ms/byte) is **mostly due to implementation optimization**.
BPEByte was measured with a varlen trunk + torch.compile + CUDA graph; H-Net with the public eager code in padded (mask) mode.

- **Prefill**: the bottleneck is the main Transformer (81%). The gap splits into three parts.
  1. H-Net was measured in mask mode, padding the chunk count to the batch max (2,649). The public code's packed (varlen) mode gives −14%.
  2. Only BPEByte benefited from torch.compile (−26%). H-Net already uses Triton fused RMSNorm and flash-attn, so compile gives no gain (SwiGLU compile ±0%).
  3. The remainder is architectural. H-Net chunks are shorter (3.74 vs 4.40 B), so there are 17.5% more trunk positions, and its byte-resolution layers are heavier (d=1024 Mamba2 4+4 layers vs d=512 attention 3+3 layers).
- **Decode**: the bottleneck is CPU launch/sync, not GPU compute. Of 10.1 ms/byte wall time, the GPU is busy only 1.96 ms/byte (19%).
  - The encoder/decoder Mamba2 steps that run every byte take 2.5 ms/byte each, but their GPU time is 0.16 ms, and wrapping them in a CUDA graph brings them to 0.16 ms (14x).
  - Each byte costs 215 kernels and 18 host syncs/memcpys (boolean indexing in the chunk/dechunk steps, etc.).
  - With CUDA graphs the lower bound is ~2.0 ms/byte, on par with optimized BPEByte (2.22).
  - The one architectural difference: H-Net decides boundaries on the GPU in the middle of the step, so the graph must be split in two with one extra host sync per byte. BPEByte decides boundaries before the step on the CPU (OnlineBPE), so it only selects one graph.

## Prefill breakdown (CUDA events, ms, 9×8,192 B)

| component | 1-stage mask (paper setting) | 1-stage packed | 2-stage packed |
|---|---:|---:|---:|
| encoder (byte, Mamba2×4, d=1024) | 100.9 | 101.3 | 101.8 |
| residual_proj (fp32 Linear) + routing + chunk + dechunk | 23.0 | 21.8 | 22.0 |
| stage-1 encoder + decoder (d=1536) + routing | — | — | 238 |
| **main Transformer** (d=2048) | **968.5 (81%)** | **794.0 (78%)** | 566.4 (55%) |
| decoder (byte, Mamba2×4) | 100.3 | 100.7 | 101.5 |
| embed + lm_head + other | 5.9 | 5.8 | 8.9 |
| **Total** | **1,187.7 (16.5 ms/KiB)** | **1,023.1 (14.2)** | **1,037.0 (14.4)** |

- Trunk positions: 1-stage chunks/row mean 2,191, max 2,649 → mask mode 23,841 vs packed 19,720 (+21%). 2-stage: stage0 3,400/row, main 1,442/row.
- By kernel type (1-stage packed): GEMM 778, flash-attn 72, Triton norm 60, Mamba2 SSD scan 55, conv1d 11 ms. GEMM is 76%.
- torch.compile (SwiGLU, main + byte layers): mask 1,182 → 1,200, packed 1,020 → 1,024 ms. No effect.

### BPEByte on the same GPU (eager, `lingua/apps/aunet/bench/bench_prefill_breakdown.py`, fmha)

| component | BPEByte (ms) | H-Net 1-stage packed (ms) |
|---|---:|---:|
| byte-resolution layers (enc + dec + down/up or routing/dechunk) | 62.8 + 64.2 + 16.3 = **143** | 101.3 + 100.7 + 21.8 = **224** |
| trunk / main | varlen 904.5 (16,784 positions, 53.9 µs/position) | 794.0 (19,720 positions, 40.3 µs/position) |

- Comparing eager vs. eager without padding, H-Net (1,023 ms) is equal to or slightly faster than BPEByte (gpu-node eager varlen 1,082 ms). H-Net's per-position trunk cost is lower (fused kernels).
- After compile, BPEByte's trunk is ~40 µs/position (1,082 → 799 ms, −26%), matching H-Net. The remaining difference is then +17.5% trunk positions (~120 ms) plus the byte-resolution layer difference (~80–110 ms), consistent with the 229 ms gap between optimized BPEByte (794 ms) and H-Net packed (1,023 ms).

## Decode breakdown (bs1, 4 KB context, ms/byte)

| component | 1-stage | 2-stage | calls/byte (1s / 2s) |
|---|---:|---:|---|
| encoder step (byte, Mamba2×4) | 2.52 | 2.50 | 1 / 1 |
| decoder step (byte, Mamba2×4) | 2.53 | 2.51 | 1 / 1 |
| routing + chunk + dechunk + residual_proj | 0.78 | 0.77 | 1 / 1 |
| stage-1 enc/dec/routing | — | 3.08 | — / 0.44 |
| **main step** | **4.47** (14.8 per call) | 3.31 | 0.30 / 0.20 |
| embed + lm_head | 0.07 | 0.07 | 1 / 1 |
| **Total (sync-instrumented)** | 10.63 | 12.60 | |
| wall without instrumentation | **10.07** | **12.56** | |
| GPU busy (profiler) | **1.96** | **1.88** | |
| kernels / byte | 215 | 251 | |
| host syncs/memcpys / byte | 18 | 23 | |

- 1-stage boundary step 20.1 ms, non-boundary step 5.7 ms. Most of the non-boundary step is launch overhead of the 8 Mamba2 step layers.
- Boundary rate (this text): 1-stage 0.302, 2-stage stage0 0.439.

### Verifying launch overhead (`hnet_opt_headroom.py`, 1-stage, ms per call)

| | eager wall | GPU busy | CUDA graph replay |
|---|---:|---:|---:|
| encoder.step (Mamba2×4) | 2.23 | 0.164 | 0.158 |
| decoder.step (Mamba2×4) | 2.43 | 0.170 | 0.163 |
| main.step (Transformer×24) | 16.67 | 5.39 | (not measured: KV offset is a Python int) |

- Mamba2 `step()` has no host sync. One Mamba2 layer has ~10 kernels (in_proj, causal_conv1d_update, Triton selective_state_update, gated RMSNorm, out_proj, 2 state copies, etc.), and each one's Python/Triton launch cost exceeds its GPU compute.
- Lower-bound estimate: encoder+decoder graphs 0.32 + main GPU 5.4 × 0.30 = 1.6 + routing etc. → ~2.0 ms/byte, on par with optimized BPEByte at 2.22 ms/byte.
- The 2-stage main.step headroom measurement failed because main is an HNet object (`headroom_2stage.log`); only prefill numbers are in the log.

## Files

| File | Contents |
|---|---|
| `profile_hnet_components.py` | per-component prefill (CUDA events, mask/packed) + decode (sync instrumentation, profiler) |
| `hnet_opt_headroom.py` | prefill compile, decode Mamba-step CUDA graph, main-step GPU time |
| `components_gpu-node.json`, `components.log` | main 1-stage/2-stage measurement |
| `headroom_1stage_gpu-node.json`, `headroom_*.log` | headroom experiments |
| `bpebyte_prefill_breakdown_gpu-node.json` | BPEByte stage breakdown on the same GPU (eager, random weights; timing does not depend on weights) |

(JSON/log raw results not included.)

Run: `CUDA_VISIBLE_DEVICES=0 HNET_REPO=/path/to/workspace/hnet /path/to/home/miniconda3/envs/spacebyte/bin/python profile_hnet_components.py models=hnet_1stage_XL,hnet_2stage_XL OUT=...`

---

# Addendum (2026-10-09, afternoon): applying the same optimizations to H-Net

## Re-measured comparison on the same GPU (gpu-node A5000 GPU 0, exclusive)

BPEByte was run with the paper script (`../scripts/run_all.sh`, `ONLY="prefill_bpebyte decode_bpebyte"`), H-Net with `hnet_fast.py`, on the same text and protocol. Raw results are in `samehost/` (not included).

| Model / path | prefill ms/KiB | decode ms/byte | paper (gpu-node) |
|---|---:|---:|---|
| BPEByte, paper setting (eager, fixed trunk 3,200) / original generator | 24.8 | 11.15 | 24.3 / 12.32 |
| BPEByte, eager (varlen trunk / static step) | 15.2 | 8.06 | 15.0 / 8.52 |
| **BPEByte, optimized** (varlen + compile + graph / compile + graph + tc + ring) | **11.35** | **2.27** | **11.0 / 2.22** |
| H-Net 1-stage, public code mask mode / public `step()` | 16.47 | 9.35 | 15.5 / 9.78 |
| H-Net 1-stage, packed (no padding) / — | 14.18 | — | — |
| H-Net 1-stage, packed + compile (main Block) | 14.46 | — | — |
| **H-Net 1-stage, optimized** (packed / CUDA graph) | **14.18** | **2.02** | — |

- Optimized to the same level, **H-Net is 11% faster in decode** (2.02 vs 2.27) and **BPEByte is 20% faster in prefill** (11.35 vs 14.18).
- Decode consistency: the graph path's logits are bitwise identical to the public `step()`: over 256 steps max|Δlogit| 0, argmax agreement 100%, boundary agreement 100%.
- Prefill compile: compiling the Mamba2 Block failed because dynamo cannot trace mamba_ssm's Triton SSD path. Compiling only the main Transformer Block made it 2% slower (argmax agreement 99.7%). H-Net already uses Triton fused RMSNorm and flash-attn (with rotary) and GEMM is 76%, so there is nothing left to fuse. BPEByte's compile gain (−25%) comes from fusing the unfused norm, rotary and SwiGLU of the lingua eager path.

## Is the padding in the public code?

- `HNetForCausalLM.forward` has both paths.
  - Passing `mask` selects padded mode: `ChunkLayer.forward` gathers boundary positions to the front of each row via argsort/gather and extends all rows to the batch max chunk count.
  - `mask=None` selects packed mode: `cu_seqlens` and flash varlen, no padding.
- The public `generate.py` prefills with `mask=ones`, but at batch 1 no padding arises.
- The paper benchmark (`bench_ext_hnet.py`) passed `mask=ones` at batch 9, selecting padded mode, which raised chunks from 2,191/row (mean) to 2,649/row.

## Decode CUDA graph implementation (`hnet_fast.py: GraphStep`)

- Uses the public modules and weights unchanged and splits the step into 3 graphs.
  - A: embed → encoder.step → residual_proj → routing.step
  - host reads the boundary bit (sync 1)
  - B1 (boundary byte): main.step → dechunk → decoder → lm_head → argmax
  - B0 (other bytes): dechunk (EMA carry) → decoder → lm_head → argmax
  - host reads the argmax (sync 2)
- Two things blocked capture:
  - boolean-mask indexing in `ChunkLayer.step` and `DeChunkLayer.step` (data-dependent shapes), replaced by equivalent arithmetic per branch;
  - the KV position of main attention was a Python int (`seqlen_offset`), replaced by the `lengths_per_sample` tensor that the public MHA supports.
- Result: boundary step 5.65 ms, non-boundary step 0.44 ms, boundary rate 0.302 → 2.02 ms/byte. For BPEByte: patch step 7.35 ms, byte step 0.46 ms, boundary rate 0.263.
- The only remaining architectural cost is one extra sync per byte (the GPU decides the boundary), already included in the 2.02 above.

## Decode: 2 graphs + boundary sync vs. the whole step as one graph (`hnet_graph_variants.py`, GPU 2)

| Variant | ms/byte | logits (vs. public step) |
|---|---:|---|
| split: A → read boundary (sync) → B1/B0 → read argmax | 1.98 | identical (max\|Δ\| 0) |
| fused_oracle: whole step as one graph, branch chosen from a precomputed boundary, 1 sync | 1.97 | identical |
| always_main: one graph, main runs every byte and KV/output are discarded on non-boundaries | 5.63 | identical |

- fused_oracle is the upper bound for a conditional graph node branching on the GPU; torch 2.10 has no public API for this.
- Removing the mid-step sync saves only 0.5% (~10 µs per byte); the current approach is effectively at the bound.
- A single branch-free graph would require running main every byte, which is 2.8x slower.
