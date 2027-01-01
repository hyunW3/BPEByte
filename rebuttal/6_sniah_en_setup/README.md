# S-NIAH-1/2/3: setup and minimal code

**Reviewer question.** The S-NIAH protocol (prompt template, length cells, needle depth, scoring) is spread over
the appendix. What exactly is evaluated?

**Answer.** This folder states the protocol in one place and ships a minimal, self-contained copy of the code for
the three original S-NIAH tasks (`tab:sniah_full`, the S-NIAH column of the main table). `code/dump_items.py`
regenerates the 3,000 paper items byte for byte (`verify_items.py`: 3000 items, 0 mismatches). The repeated-haystack
variants and the needle-value variants are not covered here (`analysis/sniah_repetitive/`,
`scripts/niah/needle_variants/`).

## Files

| Path | Content | Taken from |
|---|---|---|
| `code/sniah_data.py` | builds one item (task 1/2/3, template, needle insertion) | `scripts/niah/niah_data.py` |
| `code/dump_items.py` | 3 tasks × 4 cells × 250 items as jsonl (haystack-size mode and fit mode) | `scripts/niah/dump_sniah_pairs.py`, `dump_sniah_fit_pairs.py` |
| `code/verify_items.py` | checks generated items against the paper's pair files | – |
| `code/score_items.py` | scores an item file with one model (teacher-forced greedy exact match) | `analysis/sniah_repetitive/scripts/score_items.py` |
| `code/summarize.py` | accuracy per cell with 95% CI, task means, 3-task mean, accuracy by needle depth | – |

## Tasks

Three single-needle tasks of RULER (Hsieh et al., 2024).

| Task | Haystack | Needle value |
|---|---|---|
| S-NIAH-1 | a repeated noise sentence (90 B) | 7-digit number |
| S-NIAH-2 | a span of DCLM text | 7-digit number |
| S-NIAH-3 | a span of DCLM text | UUID (`8-4-4-4-12`, lowercase hex) |

- **DCLM pool.** Documents of at least 200 characters from the first file of the training shards, joined by blank
  lines up to about 3M characters. A span starts at a random position, so it can start inside a word.
- **Key.** One of 20 common nouns (`forest`, `harbor`, `candle`, ...).

## Prompt template (colon-free)

```
{INSTRUCTION}\n\n{haystack with needle}\n\n{QUERY}
```

- **Instruction:** `Some special magic numbers are hidden within the following text. Make sure to memorize them. I will quiz you about the numbers afterwards.`
- **Needle:** `One of the special magic {numbers|UUIDs} for {key} is {value}. `
- **Query:** `What is the special magic {number|UUID} for {key} mentioned in the provided text? The special magic {number|UUID} for {key} is`
- **Answer (continuation):** `" " + value`

RULER writes the needle as `is: {value}` while the query ends in `is`. The first answer token then differs from
the text that follows `is` in the needle, which penalizes only the subword model. Needle and query therefore both
use `is {value}` / `is`: the boundary before the value is the same string in the needle and before the answer.

The needle is inserted at character `int(len(body) * depth)`, moved right to the next space, and placed before
that space (so it is attached to the preceding word).

## Length cells, depth, seed

| Cell | Sized by | BOS + prompt + answer, bytes (S-NIAH-1 / 2 / 3) |
|---|---|---|
| 0.5k | haystack body of 512 characters | 830–836 / 830–1,013 / 882–936 |
| 1k | haystack body of 1,024 characters | 1,342–1,348 / 1,342–1,535 / 1,394–1,864 |
| 2k | haystack body of 2,048 characters | 2,366–2,372 / 2,366–3,179 / 2,418–3,149 |
| 4k (fit) | whole input ≤ 4,096 bytes | 4,096 / 4,094–4,096 / 4,095–4,096 |

- The 0.5k–2k labels are haystack sizes; instruction, needle and query add about 310 bytes.
- The 4k cell is fitted per item (binary search on the haystack size from a saved RNG state) so that the whole
  input fits models with a 4,096-byte limit (BLT), which would otherwise silently drop the start of the prompt.
- Needle depth of item i in a cell is (i + 0.5) / 250; depth 0 is the start of the prompt, the query is at the end.
- Seed 0. The haystack cells restart `random.Random(0)` per (task, length); the fit cell uses one stream per task.
  Draw order: key, span start, value.
- 250 items per cell, 1,000 per task, 3,000 in total.

## Scoring

Teacher forcing on `prompt + " " + value`; an item is correct when every token of the answer span equals the
argmax prediction (lm-eval `is_greedy`). No partial credit. Each model predicts in its own units (subword tokens,
bytes or patches), but all models score the same byte string.

## Models and environments

| Model | Checkpoint / setting | `--family` |
|---|---|---|
| Transformer | `main/main/1.3B/llama_1.8B_paper`, step 60000 | `llama` |
| AUNet | `main/main/1.3B/aunet2_1.3B`, step 180000 | `aunet` |
| BPEByte | `main/main/1.3B/bpebyte_br_greedy_root_1.3B`, step 180000 | `bpebyte` |
| BLT θ=1.34 | official bytelatent code, entropy model with 512-byte windows, batch 1, max length 4,096, threshold 1.335442066192627 | `blt` |
| BLT θ=1.61 | same, `--threshold 1.6093749403933089` (compression-matched) | `blt` |
| H-Net | `cartesia-ai/hnet_1stage_XL`, max length 8,192 | `hnet` |

Transformer / AUNet / BPEByte run in the lingua environment (`PYTHONPATH=lingua`,
`scripts/fflm/fflm_probe.py::build_generator`). BLT and H-Net use `build_blt_official` / `build_hnet_lm` of
`scripts/probes/ext_ci/run_ext.py` in their own environments (`BLT_WEIGHTS` = directory of the BLT weights).

## Commands

```bash
export AUNET_ROOT=/path/to/workspace/AUNet
cd rebuttal/6_sniah_en_setup/code
python dump_items.py --haystack 512 1024 2048 --fit 4096 --out items.jsonl      # CPU, about a second
python verify_items.py items.jsonl                                              # "3000 items, 0 mismatches"
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$AUNET_ROOT/lingua \
  python score_items.py --family bpebyte --items items.jsonl --out scored/bpebyte.jsonl
python summarize.py scored/*.jsonl
```

One output row is `{"task", "cond", "length", "depth", "key", "exact", "loglik", "family"}`.

## Paper results (mean over the four lengths)

| Model | S-NIAH-1 | S-NIAH-2 | S-NIAH-3 | 3-task mean |
|---|---:|---:|---:|---:|
| Transformer | 1.00 | 1.00 | 0.94 | 0.978 |
| AUNet | 1.00 | 0.99 | 0.55 | 0.848 |
| BPEByte | 1.00 | 1.00 | 0.96 | 0.985 |
| BLT θ=1.34 | 0.95 | 0.99 | 0.98 | 0.977 |
| BLT θ=1.61 | 0.93 | 0.99 | 0.98 | 0.968 |
| H-Net | 1.00 | 0.96 | 0.86 | 0.939 |

## Notes for reuse

1. Keep the string before the value identical in the needle and before the answer (see the template above).
2. Check input length in bytes (`scored_bytes_with_bos`); `dump_items.py` warns above 4,096 bytes.
3. Generate the item file once and score the same file with every model.
4. S-NIAH-1 repeats a 90-byte sentence; an entropy-based patcher can produce very long patches on it.
