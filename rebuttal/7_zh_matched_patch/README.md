# Chinese: AUNet with a matched patch length, and S-NIAH-zh

**Question.** On Chinese, AUNet's default whitespace rule forms patches about six times longer than BPEByte's
(21.25 vs 3.43 bytes). Is AUNet's deficit there caused by rule-based patching, or only by the patch length?

**Answer.** AUNet retrained with a Fixed Pattern at BPEByte's patch length (3- and 4-byte patches in turn, 3.40 bytes
per patch) closes most of the gap in BPB (1.490 -> 1.125; BPEByte 1.068) and in downstream accuracy (40.0 -> 48.3;
BPEByte 49.1). In retrieval it stays far behind: 19.8% on a Chinese S-NIAH, against 81.7% for BPEByte and 79.0% for the
Transformer. `results.md` holds the tables.

## What is in this folder

| File | Content |
|---|---|
| `zh_models.py` | the compared runs (label, run directory, family); read by every script |
| `zh_paired_bootstrap.py` | 95% paired-bootstrap CIs and pairwise tests for downstream accuracy and the robustness groups |
| `sniah_zh/dump_items_zh.py` | seeded generator of the 3,000 S-NIAH-zh items (S-NIAH-1/2/3 x 1k/2k/4k/8k bytes x 250) |
| `sniah_zh/sniah_zh.yaml`, `eval_sniah_zh.yaml` | lm-eval task (teacher-forced value, `acc` = every answer unit is the argmax) and the evaluation config |
| `sniah_zh/run_sniah_zh.sh` | scores one checkpoint (`apps.aunet.eval` for byte models, `apps.main.eval` for the Transformer) |
| `sniah_zh/summarize_zh.py` | per-cell / per-task accuracy, paired-bootstrap CIs and pairwise tests |
| `sniah_zh/probe_sniah_zh.py`, `run_probe.sh`, `analyze_probe.py` | diagnostic: position of the first wrong answer unit and the predicted byte |
| `sniah_zh/gen_copy_items.py`, `analyze_copy.py` | diagnostic: repeated-string copy probe at distances of 0 to 4,096 bytes |
| `results.md` | the numbers reported in the paper |

The evaluation uses the release `lingua/` code unchanged.

**Not in this folder.** The training configs of the Chinese runs and the fineweb2-zh shard preparation are not
included here, nor are the task definitions and perturbation generators of the Chinese downstream and robustness
evaluation; `zh_paired_bootstrap.py` documents the result files it reads. The Fixed Pattern rule itself is the
fixed-stride patcher of the 100M parser ablation (`analysis/parser_ablation_100M/`, strategy `stride`).

## S-NIAH-zh protocol

The English S-NIAH-1/2/3 (`scripts/niah/niah_data.py`) with translated prompts.

- Haystack: a repeated Chinese noise passage (S-NIAH-1) or held-out fineweb2-zh text (S-NIAH-2/3; a shard that shares
  no document with the training shards).
- Needle: `{key}的一个特殊魔法{noun}是{value}。`, inserted at the next sentence end after relative depth `(i + 0.5) / 250`.
  The value is a 7-digit number (S-NIAH-1/2) or a UUID (S-NIAH-3).
- Query: ends in `...{key}的特殊魔法{noun}是`; the answer is the bare value, with no delimiter.
- Cells are sized in bytes (1,024 / 2,048 / 4,096 / 8,192 including BOS). Every item also fits the Transformer's
  2,482-token window, so all models score the same untruncated items.
- Score: the item is correct if every answer byte (token for the Transformer) is the argmax under teacher forcing.
- RNG: one seed-0 generator per (task, cell); the items are reproducible from the held-out shard.

## Commands

```bash
export AUNET_ROOT=/path/to/workspace/AUNet                 # repository root
export AUNET_TOK=$AUNET_ROOT/tokenizer/llama3/tokenizer.model
export ZH_RUNS=/path/to/workspace/zh_runs                  # holds the run directories of zh_models.py
export ZH_VAL=/path/to/workspace/data/fineweb2_zh/fineweb2_zh_heldout.val.jsonl   # held-out jsonl with a "text" field
cd rebuttal/7_zh_matched_patch/sniah_zh

# 1) items (CPU; needs the lingua environment for the Llama 3 tokenizer)
python dump_items_zh.py --out items_zh.jsonl

# 2) score each model's final checkpoint ($ZH_RUNS/<run>/curve_ckpts/<step>) -> $ZH_RUNS/<run>/sniah_zh/<step>/results.json
GPU=0 RUN=transformer_zh_300M          bash run_sniah_zh.sh
GPU=0 RUN=bpebyte_zh_300M              bash run_sniah_zh.sh
GPU=0 RUN=aunet_fixed_pattern_zh_300M  bash run_sniah_zh.sh
GPU=0 RUN=aunet_space_zh_300M          bash run_sniah_zh.sh

# 3) tables (CPU)
python summarize_zh.py                       # S-NIAH-zh table of results.md
cd .. && python zh_paired_bootstrap.py       # downstream / robustness CIs of results.md

# diagnostics (not reported in the paper)
cd sniah_zh
GPU=0 RUN=bpebyte_zh_300M bash run_probe.sh && python analyze_probe.py
python gen_copy_items.py
GPU=0 RUN=bpebyte_zh_300M PROBE_ITEMS=items_copy.jsonl PROBE_OUT=copy.jsonl bash run_probe.sh && python analyze_copy.py
```

`run_sniah_zh.sh` and `run_probe.sh` take `STEP=` or `CKPT=` to select another checkpoint, `FAMILY=transformer` for a
Transformer run whose directory name does not start with `transformer`, and `SNIAH_ITEMS=` for another items file.

## Paper result -> script

| Paper result | Script | Input |
|---|---|---|
| S-NIAH-zh accuracies (Fixed Pattern 19.8, BPEByte 81.7, Transformer 79.0; S-NIAH-1/2/3 24.7 / 26.8 / 7.9; whitespace AUNet 0.0) | `sniah_zh/dump_items_zh.py` -> `run_sniah_zh.sh` -> `summarize_zh.py` | checkpoints |
| ± of the downstream average and of the robustness groups, table "Chinese results including AUNet" (300M rows) and the main-text Chinese table | `zh_paired_bootstrap.py` | `<run>/nosp_full/<step>/results.json` with per-item samples for `{xwinograd,hellaswag,c3}_zh_nosp` and `{hellaswag,c3}_zh_p_<perturbation>_nosp` |
| B/patch 3.40 of the Fixed Pattern row | by construction: 17 bytes per 5 patches | - |

`zh_paired_bootstrap.py` groups the perturbations as Noise (`drop`, `repeat`, `spacing`), Typo (`swap`), Homophone
(`homophone_char`, `homophone_word`), Glyph (`shape`), Script (`traditional`, `pinyin_full`, `pinyin_initials`) and
Zero-width (`zerowidth`). The CIs of one model do not depend on which other models are listed in `zh_models.py`; the
Holm correction of the pairwise tests is over the listed pairs.
