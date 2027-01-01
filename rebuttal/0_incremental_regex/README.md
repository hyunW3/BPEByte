# AUNet decode latency with an incremental regex boundary

**Question.** In the submitted version, AUNet decodes about 1.7x slower than BPEByte although it has
longer patches and a faster prefill. Is this caused by the architecture or by the boundary computation? What
happens with an incremental regex implementation, and does free-running decoding add host syncs?

**Answer.** The gap comes from the implementation. The official AUNet decoder re-runs its regex over the whole
byte buffer at every step, which costs 1.82 ms/byte on the CPU. That is most of AUNet's 2.26 ms non-boundary step.
The `min_tail` boundary applies the same regex to a short tail only and gives the same boundaries. With it,
AUNet decodes at 2.12 ms/byte, slightly faster than BPEByte (2.22). Both decoding modes perform exactly one host
sync per step. Limitation: on input without whitespace (despaced text) the tail grows to the whole prefix, so
the cost stays O(n^2) per byte, the same as the official rule.

**Paper numbers from this folder.** The CPU cost of the boundary computation per decoded byte (released rule
1.82 ms, incremental rule 0.02 ms; column "Boundary computation" below, `parser_ms_per_byte` of
`decode/bench_fast_decode.py`), the exactness check ("11M bytes of web text, code, and adversarial inputs",
`checks/min_tail_check.py`), and the statement that the incremental rule is as slow as the released one on text
without whitespace (despaced tables below). The decode latencies in the paper's tables (AUNet incremental 1.84,
released 3.72 ms/byte) use the same `RegexMinTailBoundary` / `OfficialRegexBoundary` classes of
`decode/fast_decode.py`, but with FlashAttention in the trunk; they are measured by
`../2_batch_inference/` (`aunet_boundary=min_tail|official`, B=1). The latencies below use PyTorch's scaled
dot-product attention in every model, as the submitted version did.

## The min_tail boundary (`decode/fast_decode.py`, `RegexMinTailBoundary`)

The decoder only needs the boundary flag of the newest byte t (`get_levels_mask(buffer)[-1]`) under the
checkpoint's rule (`word1: 1@1`). `min_tail` applies the official regex function to `buf[lo:]`. Here `lo` is
the position right after the last ASCII whitespace that keeps byte t-1 inside the tail, moved further left if
it would start on a UTF-8 continuation byte. On text with whitespace, the tail is about one word long. The
docstring explains why the result equals the full re-application. It is checked empirically on 10,970,995 bytes
(`checks/min_tail_check.py`).

`decode/` is a superset of `inference_speed/{fast_decode,bench_fast_decode}.py`. It adds:
- the boundary classes `RegexMinTailBoundary` and `RegexFSMBoundary` (the latter is an earlier variant, not reported);
- `aunet_boundary=official|window|fsm|min_tail`;
- per-byte parser timing (`parser_ms_per_byte`);
- `prefill_mask_eager=1`, which builds small prefill block masks without `torch.compile`. On despaced prompts, the
  compiled `create_block_mask` faults while autotuning. The mask is identical, and prefill is not timed;
- `sync_profile=1`, which counts host syncs.

The decode path for the other boundaries is unchanged. `decode_kernels.py` / `DK=1` (fused decode kernels) are
included for completeness only. All reported numbers use `DK=0`, the submitted paper's decode path.

## Setup

- Code: the release `lingua/` (put it on `PYTHONPATH`), plus `regex` and the environment from `lingua/setup`.
- Checkpoints under `$AUNET_CKPT_ROOT`: `bpebyte_br_greedy_root_1.3B`, `aunet2_1.3B` (step 180000) and
  `llama_1.8B_paper` (step 60000), all as `consolidated/`.
- Text: `bpb_windows.jsonl` (the held-out DCLM windows used by `inference_speed/`).
- Text for the exactness check only: `DCLM_VAL` (DCLM validation documents, read until 5 MB) and `CODE_DIR`
  (Rosetta Code py/go/c programs, `<lang>/<lang>.val.jsonl`).
- Hardware for the reported numbers: 4x RTX A5000 (200 W power limit) on the node that measured the paper's
  latency table. All four models ran in one session (5 repetitions, GPU assignment rotated, no co-tenant processes).

## Commands

```bash
export LINGUA=$AUNET_ROOT/lingua PY=python AUNET_CKPT_ROOT=... AUNET_TOK=.../llama3/tokenizer.model \
       REAL_TEXT=.../bpb_windows.jsonl DCLM_VAL=... CODE_DIR=...
bash run_all.sh                     # exactness check, CPU parser scaling, GPU latency (normal + despaced)
GPU=0 bash run_sync_count.sh sync/  # host syncs per step (teacher-forced vs free-running)
```

| Script | Produces |
|---|---|
| `run_decode_latency.sh` + `decode/aggregate.py` | decode latency table (`results/latency_normal_dk0.md`, `results/latency_despace_dk0.md`) |
| `checks/min_tail_check.py` (48 shards) | exactness vs the official rule (`results/min_tail_check_summary.json`) |
| `checks/despace_parser_scaling_min_tail.py`, `make_despace.py` | CPU boundary cost vs prefix length (`results/parser_scaling_min_tail.json`) |
| `run_sync_count.sh` (`bench_fast_decode.py sync_profile=1`) | host syncs per step |

## Results

Decode latency, normal text (ms/byte, mean ± 95% CI over 5 runs; paper protocol, `DK=0`, SDPA attention):

| Model | Decode | Submitted version | Boundary byte (ms) | Non-boundary byte (ms) | Boundary computation (ms/byte) | Boundary rate |
|---|---:|---:|---:|---:|---:|---:|
| Transformer 1.8B | 1.915 ± 0.020 | 1.92 | – | – | – | – |
| BPEByte 1.3B | 2.222 ± 0.027 | 2.23 | 7.19 | 0.450 | 0.0005 | 0.263 |
| AUNet 1.3B, official boundary | 3.900 ± 0.029 | 3.86 | 8.89 | 2.264 | 1.82 | 0.247 |
| AUNet 1.3B, min_tail boundary | **2.123 ± 0.023** | – | 7.16 | 0.468 | 0.019 | 0.247 |

Despaced input (one document, 3,839 B prompt + 256 teacher-forced bytes):

| Model | Normal text | Despaced | Boundary computation, despaced |
|---|---:|---:|---:|
| Transformer | 1.915 | 2.275 ± 0.023 | – |
| BPEByte | 2.222 | 2.404 ± 0.028 | 0.0006 |
| AUNet, official | 3.900 | 119.2 ± 1.1 | 118.4 |
| AUNet, min_tail | 2.123 | 119.2 ± 0.7 | 118.3 |

CPU boundary cost (ms/byte, mean over 64 bytes after a prefix of the given length):

| Prefix | Natural: official | Natural: min_tail | Despaced: official | Despaced: min_tail |
|---|---:|---:|---:|---:|
| 512 B | 0.246 | 0.011 | 2.41 | 2.44 |
| 2 KB | 0.898 | 0.011 | 33.6 | 33.8 |
| 8 KB | 3.58 | 0.011 | 507 | 506 |

Exactness of min_tail vs the official full re-application (new-byte boundary flag): **0 mismatches in
10,970,995 bytes**. The bytes are:

| Input | Bytes |
|---|---:|
| DCLM validation documents | 5,016,084 |
| DCLM benchmark continuations | 23,040 |
| random fuzz | 229,941 |
| code | 43,532 |
| long-whitespace runs (grid and random) | 1,811,459 |
| adversarial counterexamples (A) | 1,332 |
| repetition grid (B) | 2,117,628 |
| exhaustive short strings (C) | 1,623,630 |
| invalid UTF-8 (D) | 104,349 |

Host syncs per decode step (`sync_profile=1`, `DK=0`):

| Model | Teacher-forced | Free-running |
|---|---:|---:|
| BPEByte | 1.004 | 1.000 |
| AUNet (official) | 1.004 | 1.000 |
| AUNet (64-byte window variant) | 1.004 | 1.000 |
| Transformer | 1.018 | 1.000 |

The one sync per step is the device-to-host read of the sampled byte (`next_tok.item()`). The values above 1
come from one extra sync per run. The boundary computation is pure CPU code with no CUDA calls, so min_tail does
not change this count. Run `run_sync_count.sh`, which includes min_tail, to verify.
