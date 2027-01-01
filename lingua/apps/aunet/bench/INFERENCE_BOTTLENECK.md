# BPEByte 1.3B vs Llama 1.8B inference bottlenecks: prefill / decode (gpu-node RTX A5000)

Run with the main checkout code (the version matching the checkpoints): `PYTHONPATH=<AUNet>/lingua python apps/aunet/bench/<script>.py ...`
- `bench_varlen_prefill.py`: paper-protocol prefill + varlen trunk
- `bench_fast_decode.py` + `fast_decode.py`: eager generator vs. sync-free static step (eager / CUDA graph / torch.compile+graph)
- `bench_prefill_breakdown.py`, `bench_decode_profile.py`: per-stage breakdown and profiling (first-pass analysis)

Raw results: `results_2026-10-04/*.json` (not included). Checkpoints: BPEByte `bpebyte_br_greedy_root_1.3B/0000180000`, Llama `llama_1.8B_paper/0000060000`.

## 0. Summary (gpu-node RTX A5000, exclusive, 2026-10-04, real 1B-class checkpoints)
Measurement conditions:
- prefill: 72 KiB of real DCLM, bf16, warmup 8 + 30 runs, including loss (BLT and H-Net up to logits).
- decode: batch 1, 4 KB prompt.
- H-Net and BLT were measured on their public code paths as-is: eager, no CUDA graph or compile.

| Model | prefill ms (ms/KiB) | decode ms/byte | Notes |
|---|---:|---:|---|
| Llama 1.8B, eager | 1077 (15.4) | 3.90 | 4.27 B/token |
| Llama 1.8B, compile (+graph) | 833 (11.9) | 1.81 | |
| BPEByte 1.3B, paper setting (eager, fixed trunk) | 1746 (24.3) | 11.35 | original generator |
| BPEByte 1.3B, varlen trunk, eager | 1082 (15.0) | — | |
| BPEByte 1.3B, optimized | **794 (11.0)** | **1.89** | prefill: varlen+compile / decode: compile+graph+tc+ring |
| H-Net 1-stage XL (public, flash) | 1114 (15.5) | 8.96 | cached `step()` |
| H-Net 2-stage XL (public, flash) | 1071 (14.9) | 11.35 | cached `step()` |
| BLT-1B, threshold 1.335 (public) | 3150 (43.8) | 163.4 | entropy 470 + model 2642 ms, 3.64 B/patch, decode nocache |
| BLT-1B, threshold 2.85 | 1740 (24.2) | 99.7 | 19.2 B/patch (deviates from the 4.5 B design) |

- BLT: with per-row entropy and the xformers 512 window, the public threshold yields 3.64 B/patch. The earlier 1.13x came from a bug that computed entropy over concatenated batch rows.
- BLT has no cached decoder, so every byte reruns the entropy model + full forward (patching alone is 32 ms).

### 0b. Common decode protocol: context within 4,096 B (BLT context) (2026-10-04 16:44–16:58, GPU 3, exclusive)
Conditions:
- All models use the same text slices (from the concatenated `bpb_windows.jsonl` text, stride 8192, 3 prompts + 1 warmup).
- Input is BOS + 3,839 B prompt; the following 256 B are decoded with teacher forcing, 4,096 B in total.
- Llama decodes the 57 tokens covering the same 256 B (3.83 B/token on this text).
- Real checkpoints, batch 1.

| Model / path | ms/byte |
|---|---:|
| Llama 1.8B original eager generator | 4.30 |
| Llama 1.8B CUDA graph | 2.25 |
| Llama 1.8B compile + graph | **1.91** |
| BPEByte 1.3B original eager generator | 12.32 |
| BPEByte static eager / graph / compile | 8.52 / 5.10 / 4.40 |
| BPEByte compile + graph + trunk compact + ring | **2.22** |
| H-Net 1-stage XL (public cached step) | 9.78 |
| H-Net 2-stage XL (public cached step) | 11.70 |
| BLT-1B threshold 1.335 (public, nocache, 512 window) | 144.3 (patching 30.6) |

- On this text the BPEByte boundary rate is 0.263 (the earlier 4 KB slice: 0.209), hence slightly slower than the previous section.
- After optimization, BPEByte/Llama is 1.16x.

### 0c. Diagnosing BLT B/patch 3.64 vs. guide 4.08 (`diag_blt_bpatch.py`)
Same counting as the guide's `check_blt_window.py` (only patches starting at real bytes; BOS and padding excluded).

| Condition | B/patch |
|---|---:|
| A guide method: each of 320 windows, BOS, bs1 | 4.075 |
| A19 same method, first 19 windows only | **3.646** |
| B latency-bench rows (concatenated 18x4096, no BOS, bs18) | 3.642 |
| C rows of B, bs1 | 3.642 |
| D C + BOS | 3.623 |
| E 320 windows, bs18 | 4.075 |

- The cause is the **text sample**: the latency bench's 72 KiB covers only the first ~19 windows, which have above-average entropy.
- Batch size (B=C, A=E), BOS (C vs D) and concatenated row layout have no effect. The window is applied correctly.
- Other models use the same 72 KiB, so the latency comparison is fair, but the table's B/patch should not be compared directly with the guide's 4.08.

## 1. Prefill: paper protocol (2026-10-04)
Conditions: real DCLM text, BPEByte 9x8192 B, Llama 4x4096 tok (69.8 KiB), bf16, eager SDPA, including loss, warmup 8 + 30 runs.

| | random ms | ckpt ms | ms/KiB (ckpt) | loss (ckpt) |
|---|---:|---:|---:|---:|
| BPEByte `model.forward` (paper setting) | 1688 | 1762 | 24.5 | 3.00729 |
| BPEByte fixed trunk 3200 (reimplementation) | 1749 | 1784 | 24.8 | 3.00729 |
| BPEByte dynamic-length trunk (batch max 1958, SDPA) | 1124 | 1139 | 15.8 | 3.00729 |
| **BPEByte varlen trunk** (xformers BlockDiagonalCausalMask) | **1075** | **1085** | **15.1** | 3.00755 |
| Llama 1.8B | 1086 | 1085 | 15.5 | — |

- Patches/row 1800–1958 (mean 1865); trunk cap 3200.
- varlen is −36 to −38% vs. `model.forward`, and per KiB **equal to or 3% faster than Llama**.
- Dynamic length alone gives ~92% of the gain. Loss is identical (the +0.00026 of varlen is an sdpa↔fmha numerical difference).
- Weights (real vs. random) do not affect time (±4%).

### 1b. Prefill with sync removal + CUDA graph / torch.compile (`bench_prefill_opt.py`, 2026-10-04)
Same protocol. Units are ms; BPEByte input 72 KiB, Llama 69.8 KiB. Listed as ckpt / random.

| | eager | sync removed | sync removed + CUDA graph | compile | compile + graph |
|---|---:|---:|---:|---:|---:|
| BPEByte fixed trunk 3200 | 1746 / 1760 | 1790 / 1786 | 1794 / 1787 | 1339 / 1347 | 1342 / 1351 |
| BPEByte varlen trunk | 1082 / 1077 | 1083 / 1075 | 1083 / 1074 | 799 / 799 | **794 / 797** |
| Llama 4x4096 (ckpt only)* | 1077 | — | 1099 | 833 | 833 |

\* Llama eager/graph OOMs at 24 GB without `expandable_segments`, so Llama alone was re-measured with `expandable_segments` enabled. In the main run (not the same condition), compile was 818 and compile+graph 831 (random: 822 / 829).

- Prefill is GPU-bound, so sync removal and CUDA graphs have no effect (±2%).
- With the fixed trunk, sync removal is 2% slower, because IndexedMatMul was changed to compute all 16 positions for every patch row (28800 rows).
- Only torch.compile helps (−23 to −27%, kernel fusion). Combined with varlen the gains stack: 1746 → 794 ms, −55%.
- Per KiB: BPEByte varlen+compile+graph 11.0 ms/KiB vs. Llama compile 11.9 ms/KiB. **BPEByte is ~7% faster.**
- Loss is identical up to bf16/fusion noise (ckpt 3.0073 → 3.0072–3.0081).

## 2. Decode: batch 1, 4 KB prompt, 256 steps x 3 prompts, KV cache (2026-10-04, exclusive GPU)
- random: DCLM continuation fed with teacher forcing.
- ckpt: greedy free-running generation.

ms/byte (for Llama, ms/token divided by bytes/token: DCLM 4.50, generated text 4.27):

| Path | BPEByte random | BPEByte ckpt | Llama random | Llama ckpt | BPEByte/Llama (ckpt) |
|---|---:|---:|---:|---:|---:|
| original eager generator | 10.99 | 11.42 | 3.73 (16.8 ms/tok) | 3.99 (17.1) | 2.9x |
| static step, eager | 7.39 | 7.33 | 3.74 (16.8) | 3.95 (16.9) | 1.9x |
| static step + CUDA graph | 4.57 | 4.69 | 1.97 (8.9) | 2.09 (8.9) | 2.2x |
| + torch.compile | **3.91** | **4.04** | **1.67 (7.5)** | **2.17 (9.0)** | 1.9x |

- BPEByte step breakdown (ckpt): cost (ms) of the patch step (including trunk, 21%) / byte step
  - original: 25.7 / 7.7
  - static eager: 19.7 / 4.1
  - graph: 14.3 / 2.2
  - compile: 12.6 / 1.8
- Boundary rate: generated text 0.209, DCLM 0.197.
- Consistency: the logits of the 4 paths are identical to each other (ckpt, teacher-forced, 255 steps). Against the training forward (fmha), max|Δlogit| 1.8 and argmax agreement 97.6%, the same level as the original generator.
- An earlier first-pass measurement (27.8 ms/byte) was contaminated because the GPU was shared with another job. Measured exclusively, the original path is 11.0–11.4 ms/byte.

### 2b. KV-cache layout (2026-10-04 15:14–15:28, GPU 3, exclusive)
- `tc` (trunk compact): the trunk KV cache has `prompt patches×1.25 + 256` = 1472 slots instead of the byte length 4737; slots are indexed by patch.
- `ring`: the local encoder/decoder KV caches are rings of window+1 = 513 slots. Previously, despite the 512 sliding window, the whole 4737 was read with masked attention.
- Consistency: logits of all modes match the original path (argmax agreement 97–98%; only compile shows fusion-level numerical differences).

ms/byte, ckpt (free-run, boundary rate 0.209) / random (teacher-forced, 0.197):

| | original cache | + tc | + ring | + tc + ring |
|---|---:|---:|---:|---:|
| static eager | 7.63 / 7.40 | — | — | 7.38 / 7.13 |
| CUDA graph | 4.70 / 4.54 | 3.84 / 3.75 | 3.36 / 3.21 | 2.49 / 2.41 |
| compile + graph | 4.04 / 3.92 | 3.20 / 3.14 | 2.72 / 2.59 | **1.89 / 1.81** |
| (original eager generator 11.35 / 10.98) | | | | |

- Patch step / byte step (compile, ms):
  - original cache: 12.6 / 1.77
  - tc: 8.6 / 1.78
  - ring: 11.4 / 0.43
  - tc+ring: 7.4 / 0.44
- Llama ms/byte in the same run, ckpt / random:
  - original 3.90 / 3.80
  - graph 2.07 / 1.97
  - compile 1.81 / 1.68
- **BPEByte/Llama (compile): ckpt 1.04x, random 1.08x.** Before optimization it was 2.9x.
- In eager mode, shrinking the caches has almost no effect (hidden by launch overhead); it only shows with CUDA graphs.

### What caused eager kernel launches/syncs and how they were removed (`fast_decode.py`)
| Cause (original) | Replacement |
|---|---|
| `if nb > 0`, `mask_id.numel()`, `pool_mask_idcs` (nonzero), `current_tok_id[bool_mask]` | boundaries decided by a CPU incremental parser (`IncGreedyRoot`, O(1)/byte) → replay only one of 2 graphs (byte / patch) |
| `IndexedMatMul`: `torch.where` for each of 16 positions (16 syncs per byte, not capturable) | `W.index_select(0, pos)` + matmul (same formula) |
| `get_levels_mask_gen`: recomputes the whole buffer every step (0.8 ms at 4 KB) | incremental parser (0.08 µs/byte) |
| new mask/tensors created each step, `.tolist()` | fixed buffers updated in place, 1 sync per step (reading the sampled byte) |

## 3. Other findings
- The streaming boundary bug in generate.py (flushing the last byte → trunk pass on every byte) is resolved by the incremental parser.
- Remaining inefficiencies:
  - The trunk KV cache is sized by byte length (max_tokens 4736) although only the patch count (~1000) is needed, so the whole cache is read with masked attention.
  - The byte step is still ~2 ms even with graphs (hundreds of small kernels).
  - Next-step candidates: shrink the trunk cache to patch granularity, flash-decoding (cache_seqlens), kernel fusion across multiple byte steps.

## 4. First-pass analysis (2026-10-03): per-stage breakdown
- In prefill the trunk takes 89%; CPU OnlineBPE takes 14 ms per 72 KiB (<1%).
- The sdpa path ignores the encoder/decoder sliding window (512) (only relevant to the paper latency measurement).
