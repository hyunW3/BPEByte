# Batched decode throughput, and batch-1 decode latency with FlashAttention

**Question.** The latency appendix of the submission measured batch-size-1 decoding only. A broader serving
claim would need batched throughput. Separately: H-Net's released main network decodes with FlashAttention
(`flash_attn_with_kvcache`) while our decoders used PyTorch's scaled dot-product attention (SDPA), so part of
any gap between the models came from the attention kernel.

**Answer.** We extended the batch-1 decoders to B streams in lock-step for the 1B Transformer, BPEByte, AUNet,
H-Net and BLT, and put the main / global attention of every model on the same kernel
(`flash_attn_with_kvcache`; local modules keep SDPA). At B=1, BPEByte, AUNet (incremental rule) and H-Net
decode at 1.84–1.98 ms/byte, within 16% of the Transformer (1.71). As B grows, a hierarchical model runs its
global network at every step in which at least one stream closes a patch. That share rises from 26% at B=1 to
98% at B=16 (BPEByte), yet each step still emits one byte per stream. The Transformer's throughput therefore
grows 15x from B=1 to B=32, against about 4x for the hierarchical models. The efficiency claim is limited to
interactive (batch-1) decoding. No serving-level optimization was applied, such as cross-step scheduling of
global forwards or continuous batching.

## Paper numbers -> code

The decode column of the latency table, the decode-latency table (Decode / Global / Local / Rate) and the
batched-throughput table all come from the **FlashAttention setting** below. Batch-1 values are the `B=1`, W1
jobs of the same sweeps. All aggregated values are in `results/flash_ci.md`.

| Row | Job list (one line = one fresh process) | Launcher |
|---|---|---|
| Transformer | `batched/sweep/jobs_flash_transformer_aunet.tsv` (`llamaflash_*`) | `batched/sweep/launch_flash.sh` |
| AUNet (incremental) | `batched/sweep/jobs_flash_aunet_min_tail.tsv` (`aunet_boundary=min_tail`) | `batched/sweep/launch_flash.sh` |
| AUNet (released) | `batched/sweep/jobs_flash_transformer_aunet.tsv` (`aunetoffflash_*`, `aunet_boundary=official`) | `batched/sweep/launch_flash.sh` |
| BPEByte | `batched/sweep/jobs_flash_bpebyte.tsv` | `batched/sweep/launch_flash.sh` |
| H-Net | `hnet_blt/sweep/jobs.tsv` (`hnet_*`; the released main network already uses this kernel, `attn=flash` default) | `hnet_blt/sweep/worker.sh` |
| BLT θ=1.34 | `hnet_blt/sweep/jobs_bltflash.tsv` (`gattn=flash`) | `hnet_blt/sweep/worker.sh` |
| BLT θ=1.61 (batch 1 only) | `hnet_blt/sweep/jobs_blt161flash.tsv` | `hnet_blt/sweep/worker.sh` |

| Table column | Key in the per-job json (`timing`), aggregated by `hnet_blt/sweep/aggregate.py` |
|---|---|
| Decode (ms/byte), batch 1 | `ms_per_byte_per_stream` at B=1 |
| Global / Local (ms) | `ms_trunk_step` / `ms_local_step` at B=1 |
| Rate; share of global steps in the batched table | `trunk_call_rate` |
| Batched throughput (bytes/s) | `agg_bytes_per_s` at B = 1 / 4 / 16 / 32 |

Related numbers produced elsewhere: the CPU cost of the AUNet boundary (1.82 vs 0.02 ms/byte) and the exactness
check of the incremental rule on 11M bytes are in `../0_incremental_regex/`; the released H-Net `step()`
(9.36 ms/byte), the released cacheless BLT path (147.8 ms/byte), the per-step logit checks of our H-Net / BLT
decoders against them, and all prefill numbers are in `inference_speed/`.

## Settings

| | FlashAttention setting (paper tables) | Setting 1: SDPA | Setting 2: batch-oriented kernels |
|---|---|---|---|
| Main / global attention | `flash_attn_with_kvcache` on the per-row KV caches (`cache_seqlens` = row position + 1): every Transformer layer, BPEByte / AUNet trunk, BLT global Transformer; H-Net as released | default PyTorch SDPA (H-Net: its released FlashAttention kernel) | fused single-query attention kernel (`decode_kernels.py`) |
| Byte-model trunk | runs on all B rows whenever any stream closes a patch | same | runs only on the k rows that close a patch (padded to a power-of-2 bucket) |
| Run | `DK=0 BD_UP=paper BD_LOCAL=bshd BD_FUSE=1 BD_TRUNK_ATTN=flash`, `bucket=paper` (`sweep/launch_flash.sh`); BLT `gattn=flash` | `DK=0 BD_UP=paper BD_LOCAL=bshd BD_FUSE=1`, `bucket=paper` (`sweep/jobs_paper.tsv`, `sweep/launch_paper.sh`); H-Net as released (an `attn=sdpa` control exists in `hnet_batched.py`, not reported) | `DK=1`, `bucket=pow2` (`sweep/jobs.tsv`) |
| B=1 Transformer / BPEByte / AUNet released rule (ms/byte) | 1.71 / 1.90 / 3.72 | 1.96 / 2.28 / 3.96 (submitted version: 1.92 / 2.23 / 3.86) | 1.58 / 1.67 / 3.32 |

Settings 1 and 2 are the earlier measurements (tables in `results/batched_ci_paper.md`, `batched_ci_opt.md`,
`hnet_blt_ci.md`); they are kept because the decoders are the same code with other switches. H-Net and BLT have
no batched decoder in their releases. We extended our batch-1 decoders the same way, keeping the released modules
and weights: H-Net from `inference_speed/hnet/hnet_fast.py`, BLT from `inference_speed/blt/blt_graph.py`.

Workloads: **W1** = BOS + 3,839 B prompt + 256 generated bytes (the protocol of the latency appendix;
Transformer: 57 tokens). **W2** = BOS + 511 B prompt + 512 bytes (Transformer: 134 tokens; not in the paper).
Both are teacher-forced on held-out DCLM (`bpb_windows.jsonl`). Each (model, workload, B) has 5 fresh-process
repetitions in rep-major order; ± is the 95% t-CI. Hardware: RTX A5000 24 GB, one process per GPU on a 4-GPU
node, each job started only when its GPU holds no other process (foreign processes are logged to
`cotenant.log`).

## Code

| Path | Content |
|---|---|
| `batched/batched_decode.py` | lock-step batched decoder for BPEByte / AUNet / Transformer, captured as CUDA graphs; `BD_TRUNK_ATTN=flash` routes the trunk (Transformer: every layer) through `flash_attn_with_kvcache`. Imports `fast_decode.py` from `../0_incremental_regex/decode/` (the superset with the `min_tail` rule; override with `FAST_DECODE_DIR`) |
| `batched/bench_batched.py` | protocol, timing and correctness checks (`check=1`: batched vs batch-1, row-order reversal, bucket padding); `aunet_boundary=official\|min_tail\|window\|inc` |
| `batched/ablate_b1.py` | B=1 ablation of the `BD_*` switches |
| `batched/decode_kernels.py`, `batched/dk_run.py` | `DK=1` kernels (setting 2); `dk_run.py` runs a script with them applied (no-op with `DK=0`) |
| `batched/aunet_incremental.py` | incremental DFA boundary for AUNet (`aunet_boundary=inc`; only in the setting-2 json, not reported) |
| `batched/sweep/` | `jobs_flash_*.tsv` + `launch_flash.sh <jobs> <raw>` (FlashAttention setting); `jobs_paper.tsv` + `launch_paper.sh` (setting 1); `make_jobs.py` -> `jobs.tsv` (setting 2); `worker.sh <gpu> <jobs> <raw>`; `aggregate.py <raw>` (settings 1, 2) |
| `hnet_blt/hnet_batched.py` | batched H-Net decoder on the released `hnet` repository (`attn=flash` released kernel, `attn=sdpa` control) |
| `hnet_blt/blt_batched.py` | batched BLT decoder on the official `bytelatent` code (`gattn=sdpa\|flash`, `threshold=`, `compile=0\|1`) |
| `hnet_blt/sweep/` | `make_jobs.py` -> `jobs.tsv` (H-Net, BLT with SDPA), `jobs_bltflash.tsv`, `jobs_blt161flash.tsv`, `worker.sh <gpu> <jobs> <raw>`, `aggregate.py <raw> <out prefix>` (any raw directory of this folder) |
| `results/` | `flash_ci.md` (FlashAttention setting = paper tables), `batched_ci_paper.md` (setting 1), `batched_ci_opt.md` (setting 2), `hnet_blt_ci.md` (H-Net, BLT with SDPA) |

## Commands

Environment: the `lingua` environment plus `flash_attn` (2.8.3) for the byte models and the Transformer; the
BLT environment plus `flash_attn` for `gattn=flash` (installed, or an unpacked wheel on `FLASH_SITE`). With these
xformers versions `XFORMERS_IGNORE_FLASH_VERSION_CHECK=1` is required; xformers serves the prefill and the
reference forward of `check=1` only, the decode step does not call it.

```bash
export AUNET_CKPT_ROOT=... AUNET_TOK=.../llama3/tokenizer.model REAL_TEXT=.../bpb_windows.jsonl \
       LINGUA=$AUNET_ROOT/lingua PY=python
S=batched/sweep; H=hnet_blt/sweep
# --- FlashAttention setting (paper tables), 4 GPU workers per sweep (GPUS="0 1 2 3")
bash $S/launch_flash.sh $S/jobs_flash_bpebyte.tsv           $PWD/raw/flash_bpebyte
bash $S/launch_flash.sh $S/jobs_flash_transformer_aunet.tsv $PWD/raw/flash_transformer_aunet
bash $S/launch_flash.sh $S/jobs_flash_aunet_min_tail.tsv    $PWD/raw/flash_aunet_min_tail
# H-Net (and BLT with SDPA); X, HNET_REPO, PY_HNET, PY_BLT: see hnet_blt/sweep/worker.sh
python $H/make_jobs.py 5 > hnet_blt_jobs.tsv
for g in 0 1 2 3; do bash $H/worker.sh $g $PWD/hnet_blt_jobs.tsv $PWD/raw/hnet_blt & done; wait
# BLT with FlashAttention in the global Transformer
export XFORMERS_IGNORE_FLASH_VERSION_CHECK=1 FLASH_SITE=...      # FLASH_SITE only if flash_attn is not installed in PY_BLT
for g in 0 1 2 3; do bash $H/worker.sh $g $PWD/$H/jobs_bltflash.tsv    $PWD/raw/bltflash & done; wait
for g in 0 1;     do bash $H/worker.sh $g $PWD/$H/jobs_blt161flash.tsv $PWD/raw/blt161flash & done; wait
for d in flash_bpebyte flash_transformer_aunet flash_aunet_min_tail hnet_blt bltflash blt161flash; do
  python $H/aggregate.py raw/$d raw/${d}_ci                      # -> raw/<d>_ci.{md,json}
done

# --- single run, e.g. the batch-1 decode latency of AUNet with the incremental rule
cd $LINGUA && DK=0 BD_UP=paper BD_LOCAL=bshd BD_FUSE=1 BD_TRUNK_ATTN=flash XFORMERS_IGNORE_FLASH_VERSION_CHECK=1 PYTHONPATH=. \
  python ../rebuttal/2_batch_inference/batched/dk_run.py ../rebuttal/2_batch_inference/batched/bench_batched.py \
  family=aunet aunet_boundary=min_tail bucket=paper B=1 prompt_bytes=3839 stride=8192 steps=256 n_batches=3
# families: bpebyte | aunet | llama (Transformer: steps=57); add check=1 timing=0 for the correctness checks

# --- setting 1 (SDPA) and setting 2 (batch-oriented kernels)
RAW=$PWD/results_paper/raw bash $S/launch_paper.sh
python $S/aggregate.py results_paper/raw                         # -> results_paper/batched_ci.md
python $S/make_jobs.py 5 > jobs.tsv
for g in 0 1 2 3; do DK=1 bash $S/worker.sh $g $PWD/jobs.tsv $PWD/results_opt/raw & done; wait
python $S/aggregate.py results_opt/raw
```

## Results

### FlashAttention setting (paper tables)

Batch-1 decode latency, W1 (ms per generated byte; Global / Local = time of a step that runs / does not run the
global network; Rate = share of global steps):

| Model | Decode | Global | Local | Rate |
|---|---:|---:|---:|---:|
| Transformer | 1.71 ± 0.01 | – | – | – |
| AUNet (incremental rule) | 1.84 ± 0.02 | 5.89 | 0.51 | 0.25 |
| AUNet (released rule) | 3.72 ± 0.20 | 7.74 | 2.40 | 0.25 |
| BPEByte | 1.90 ± 0.02 | 5.87 | 0.48 | 0.26 |
| H-Net | 1.98 ± 0.03 | 5.51 | 0.44 | 0.30 |
| BLT θ=1.34 | 3.72 ± 0.01 | 7.74 | 2.11 | 0.29 |
| BLT θ=1.61 | 3.35 ± 0.04 | 7.55 | 2.06 | 0.24 |

Aggregate throughput, W1 (generated bytes/s over all streams; in parentheses the share of steps that run the
global network; OOM = does not fit in 24 GB):

| B | Transformer | AUNet (incremental) | AUNet (released) | BPEByte | H-Net | BLT θ=1.34 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 594 ± 5 | 544 ± 5 (25%) | 269 ± 14 (25%) | 527 ± 6 (26%) | 505 ± 9 (30%) | 269 ± 1 (29%) |
| 4 | 2,361 ± 30 | 840 ± 10 (63%) | 335 ± 9 (63%) | 823 ± 9 (65%) | 823 ± 7 (69%) | 554 ± 3 (69%) |
| 16 | 6,555 ± 174 | 1,565 ± 21 (97%) | 412 ± 6 (97%) | 1,545 ± 27 (98%) | 1,504 ± 17 (99%) | 974 ± 9 (99%) |
| 32 | 9,155 ± 291 | 2,158 ± 25 | 448 ± 4 | 2,131 ± 32 | 2,021 ± 41 | OOM |

All B values (up to 64 on W1 and 96 on W2), W2, per-stream latency and the correctness checks are in
`results/flash_ci.md`.

### Setting 1 (SDPA in every model except H-Net's released kernel)

Aggregate throughput, W1:

| B | Transformer | BPEByte | AUNet (released rule) | AUNet (64-byte window) | H-Net | BLT θ=1.34 | BLT θ=1.61 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 521 ± 3 | 439 ± 6 | 253 ± 2 | 451 ± 11 | 505 ± 9 | 249 ± 3 | 277 ± 3 |
| 4 | 2,222 ± 26 | 725 ± 8 | 321 ± 9 | 739 ± 10 | 823 ± 7 | 509 ± 6 | 575 ± 7 |
| 16 | 6,147 ± 154 | 1,023 ± 23 | 373 ± 1 | 1,022 ± 29 | 1,504 ± 17 | 853 ± 13 | 945 ± 26 |
| 32 | 8,501 ± 187 | 1,229 ± 30 | 395 ± 2 | 1,228 ± 26 | 2,021 ± 41 | OOM | OOM |
| 64 | 10,101 ± 247 | OOM | OOM | OOM | OOM | OOM | OOM |

Transformer / BPEByte throughput ratio:

| | B=8 | B=32 | max |
|---|---:|---:|---:|
| FlashAttention setting, W1 | 3.8x | 4.3x | 4.3x (B=32) |
| Setting 1, W1 | 4.6x | 6.9x | 6.9x (B=32) |
| Setting 1, W2 | 4.5x | 6.9x | 8.1x (B=64, 96) |
| Setting 2, W1 | 3.2x | 3.2x | 3.4x (B=16) |
| Setting 2, W2 | 3.6x | 4.7x | 5.7x (B=64) |

### Correctness (teacher-forced, per stream, batched vs the batch-1 decoder)

- BPEByte and AUNet: patch boundaries agree on every stream in every setting (the AUNet reference decoder
  always uses the released rule, so this also checks the incremental rules against it). Argmax agreement is
  ≥ 0.984 (mean 0.997). Reversing the row order gives identical per-stream logits, so there is no leakage
  across rows.
- H-Net and BLT: argmax agreement is ≥ 0.990 / 0.992. Boundary flags differ in a few steps because their
  boundaries are thresholds on GPU-computed values (cosine similarity / entropy). Row-order reversal shows no
  leakage across rows.
