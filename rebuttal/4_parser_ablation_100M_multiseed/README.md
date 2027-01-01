# 100M parser ablation (Table 4) with three seeds

**Reviewer question.** Table 4's parser / vocabulary ablation uses 100M models and a single seed. For example,
OnlineBPE leads Fixed Pattern and N-gram vocab by only about one point of Avg. Do the conclusions hold across
training seeds? The ablation also reports only clean metrics; what about robustness and retrieval?

**Answer.** We retrained all eight Table 4 arms with seeds 778 and 779 (three seeds in total) and trained a
whitespace-rule AUNet on the same snapshot code with all three seeds. Every boundary-rule variant and every
non-BPE parser is worse than OnlineBPE in all three seeds. Held-out BPB increases by +0.011 to +0.053, at least
8x the seed SD. Avg drops by 0.7 to 1.5 points, in the same direction for every seed. Llama 3 32K and GPT-4o 200K
are indistinguishable from OnlineBPE. The robustness axes do not separate the variants at 100M (within ±0.5 pp).
S-NIAH does: non-BPE parsers lose 45–55 points in every seed.

## Setup

- **Code:** `analysis/parser_ablation_100M/lingua_snapshot/` (the code all seed-777 arms were trained with).
  No model-code change. The robustness evaluation uses that tree plus the release's perturbation modules
  (`scripts/robustness/make_eval_tree.sh`).
- **Seeds:** `seed` / `model.seed` / `data.seed` = 777/42/42 (paper), 778/43/43, 779/44/44. `model.seed` sets
  the weight init and `data.seed` the data order. Within one seed, all arms share init and data order, so they
  are paired.
- **Training:** 53,504 steps x 48 sequences x 8,192 B = 21.0B bytes on 2 A100 80GB per run. Keep 2 GPUs: each
  rank reads its own data chunk.
- **Clean evaluation (A100):**
  - held-out BPB and B/patch on the 320 DCLM windows;
  - 0-shot HellaSwag / ARC-E / PIQA on full sets, `acc_norm`; Avg is their mean.
- **Robustness and S-NIAH (RTX A5000):** the paper's 1B protocol.
  - HS / ARC-E / ARC-C / PIQA, at most 2,000 items per task;
  - each axis value is the 4-task mean |Δ|;
  - S-NIAH-1/2/3 x 0.5k–4k x 250 items.

## Files

| Path | Content |
|---|---|
| `configs/<arm>_s778.yaml`, `configs/<arm>_s779.yaml` | resolved training configs of the 8 Table 4 arms for seeds 778 / 779 |
| `configs/aunet_snap_s77{7,8,9}.yaml` | AUNet (whitespace rule `word1: 1@1`) on the snapshot code |
| `configs/rg_lzw.yaml` | seed-777 LZW-vocabulary arm. The other seed-777 configs are in `analysis/parser_ablation_100M/configs/` |
| `scripts/gen_seed_cfgs.py`, `scripts/gen_aunet_cfgs.py` | generate the configs above from the seed-777 configs (only name / paths / the three seeds change) |
| `scripts/build_lz_dict.py` | LZW (and LZ78) vocabulary used by `rg_lzw` |
| `scripts/train.sh` | training launcher (2 GPUs) |
| `scripts/eval_clean.sh`, `scripts/heldout_fmha_pairs.py` | held-out BPB / B/patch and downstream, per arm and vocabulary |
| `scripts/robustness/make_eval_tree.sh` | builds the evaluation tree |
| `scripts/robustness/run_robustness.sh` | runs stages `noise_pbp typo despace niah` (plus `ds heldout`; `despacefull` = Despace on the full HS / ARC-E / PIQA sets) |
| `scripts/robustness/eval_pbp_mc.py` | release `eval_pbp_mc.py` plus per-item bits (`PBP_BITS=1`), for paired CIs |
| `scripts/robustness/agg_seed.py` | axis definitions and bootstrap |
| `scripts/table4_seeds.py` | Table 4 over seeds -> `results/table4_seeds.json` |
| `scripts/robust_seeds_table.py` | robustness and S-NIAH per run -> `results/robust_seeds_table.json` |
| `scripts/paper_tables.py` | prints the rows of `tab:parser_ablation_100m` and `tab:parser_robust_seeds` (mean ± sd over seeds) from the result files |

Arms (`<arm>`): `rg_snapshot_repro` (OnlineBPE), `rg_off1` / `rg_off2` (boundary +1 / +2), `stride4p57`
(Fixed Pattern), `rg_llama3_V32k`, `rg_o200k`, `rg_randtrie_mcr` (N-gram vocab), `rg_lzw` (LZW vocab).

## Commands

```bash
A=$AUNET_ROOT; S=/path/to/workspace/ablation      # S holds configs/, runs/, tokenizer_extra/
# vocabularies: see analysis/parser_ablation_100M/README.md; LZW:
python scripts/build_lz_dict.py --algo lzw --corpus <dclm chunk.00.jsonl> --eval_corpus <dclm chunk.14.jsonl> \
       --sample_docs 20000 --n_vocab 74600 --out $S/tokenizer_extra/lzw_V74600.model
# train (one run per command, 2 GPUs)
GPUS=0,1 bash scripts/train.sh rg_lzw_s778
# clean metrics (A100)
S=$S GPU_POOL="0" ARMS="rg_lzw_s778 rg_lzw_s779" bash scripts/eval_clean.sh
python scripts/table4_seeds.py $S/ci
# robustness + S-NIAH (checkpoints laid out as $CKPT/<run>/0000053504/{consolidated,params.json})
bash scripts/robustness/make_eval_tree.sh $W/eval_tree
EVAL_TREE=$W/eval_tree CKPT=... TOK_DIR=... TOK_EXTRA=$S/tokenizer_extra NIAH_PAIRS=... WINDOWS=... OUT=$W/out \
  bash scripts/robustness/run_robustness.sh "0 1 2 3" "rg_lzw_s778 rg_lzw_s779 aunet_snap_s778"
python scripts/robust_seeds_table.py $W/out
# Despace on the full HellaSwag / ARC-Easy / PIQA sets (the Despace column of tab:parser_robust_seeds)
EVAL_TREE=$W/eval_tree STAGES="despacefull" OUT=$W/out ... bash scripts/robustness/run_robustness.sh "0 1 2 3" "<runs>"
python ../3_AUNet_capped/scripts/despacefull_table.py $W/out/despacefull --out ../3_AUNet_capped/results/despacefull_100m.json
python scripts/paper_tables.py                     # rows of tab:parser_ablation_100m and tab:parser_robust_seeds
```

## Results (mean ± SD over 3 seeds)

| | B/patch | BPB ↓ | HS | ARC-E | PIQA | Avg | Noise ↓ | Typo ↓ | Despace ↓ | S-NIAH ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| OnlineBPE | 4.58 | **1.1070 ± 0.0005** | 31.0 ± 0.1 | 33.8 ± 0.4 | 60.4 ± 0.6 | 41.8 ± 0.2 | 4.8 ± 0.3 | 5.4 ± 0.2 | 4.1 ± 0.5 | 79.2 ± 2.5 |
| boundary +1 | 4.58 | 1.1185 ± 0.0004 | 30.5 ± 0.3 | 33.6 ± 0.4 | 58.9 ± 0.4 | 41.0 ± 0.2 | 4.7 ± 0.1 | 5.3 ± 0.1 | 4.6 ± 0.4 | 84.0 ± 1.4 |
| boundary +2 | 4.59 | 1.1290 ± 0.0014 | 30.3 ± 0.1 | 32.6 ± 0.7 | 59.0 ± 0.7 | 40.6 ± 0.1 | 4.3 ± 0.1 | 5.0 ± 0.1 | 3.7 ± 0.2 | 78.4 ± 3.3 |
| Fixed Pattern | 4.56 | 1.1568 ± 0.0009 | 30.1 ± 0.2 | 34.1 ± 0.5 | 58.5 ± 0.4 | 40.9 ± 0.1 | 5.0 ± 0.2 | 5.5 ± 0.2 | 4.0 ± 0.6 | 29.0 ± 0.3 |
| Llama 3 (32K) | 4.25 | 1.1077 ± 0.0011 | 30.8 ± 0.3 | 34.5 ± 0.8 | 60.4 ± 0.3 | 41.9 ± 0.3 | 4.4 ± 0.2 | 5.2 ± 0.1 | 4.1 ± 0.8 | 84.4 ± 1.3 |
| GPT-4o (200K) | 4.63 | 1.1077 ± 0.0009 | 30.6 ± 0.2 | 34.1 ± 0.4 | 59.9 ± 0.8 | 41.5 ± 0.3 | 4.4 ± 0.3 | 5.0 ± 0.1 | 4.3 ± 0.2 | 83.8 ± 1.6 |
| N-gram vocab | 4.64 | 1.1566 ± 0.0009 | 30.0 ± 0.3 | 34.1 ± 0.8 | 58.0 ± 0.5 | 40.7 ± 0.3 | 4.8 ± 0.3 | 5.2 ± 0.4 | 3.6 ± 0.6 | 23.7 ± 5.7 |
| LZW vocab | 4.78 | 1.1602 ± 0.0005 | 29.5 ± 0.1 | 34.0 ± 0.2 | 57.3 ± 0.6 | 40.2 ± 0.2 | 4.5 ± 0.2 | 5.2 ± 0.1 | 4.0 ± 0.9 | 33.9 ± 5.0 |
| *AUNet (whitespace)* | *4.89* | *1.1121 ± 0.0024* | *31.9 ± 0.2* | *36.6 ± 0.5* | *60.5 ± 0.3* | *43.0 ± 0.1* | *6.2 ± 0.6* | *6.8 ± 0.4* | *5.4 ± 0.8* | *71.1 ± 2.9* |

Paired differences vs OnlineBPE (mean over seeds; [seed 777 / 778 / 779]):

| | ΔBPB | ΔAvg |
|---|---|---|
| boundary +1 | +0.0114 [+0.0120, +0.0111, +0.0113] | −0.74 [−1.1, −0.5, −0.6] |
| boundary +2 | +0.0220 [+0.0210, +0.0223, +0.0227] | −1.12 [−1.5, −1.0, −0.9] |
| Fixed Pattern | +0.0498 [+0.0497, +0.0494, +0.0503] | −0.86 [−1.0, −0.9, −0.7] |
| Llama 3 (32K) | +0.0006 [+0.0000, +0.0008, +0.0011] | +0.11 [−0.4, +0.2, +0.5] |
| GPT-4o (200K) | +0.0007 [+0.0002, +0.0009, +0.0010] | −0.22 [−0.3, +0.1, −0.4] |
| N-gram vocab | +0.0496 [+0.0510, +0.0495, +0.0483] | −1.07 [−0.9, −1.2, −1.1] |
| LZW vocab | +0.0532 [+0.0542, +0.0530, +0.0523] | −1.51 [−1.7, −1.3, −1.5] |
| *AUNet* | *+0.0051 [+0.0028, +0.0068, +0.0056]* | *+1.26 [+0.9, +1.3, +1.6]* |

Per-seed values and S-NIAH-1/2/3 are in `results/`. AUNet with a patch-length cap is in `../3_AUNet_capped/`.

**Despace on the full sets (`tab:parser_robust_seeds`).** The Despace column above is the 4-task mean |Δ| on at
most 2,000 items per task. The paper table instead reports the drop on the full HellaSwag / ARC-Easy / PIQA sets,
the benchmarks of Table 4 (stage `despacefull`); PBP, Noise, Typo and S-NIAH are unchanged.

| | PBP | Noise | Typo | Despace (full sets) | S-NIAH | S-NIAH-3 |
|---|---:|---:|---:|---:|---:|---:|
| OnlineBPE | 0.21 | 4.8 ± 0.3 | 5.4 ± 0.2 | 5.6 ± 0.4 | 79.2 ± 2.5 | 57.8 ± 2.7 |
| boundary +1 | 0.19 | 4.7 ± 0.1 | 5.3 ± 0.1 | 5.9 ± 0.6 | 84.0 ± 1.4 | 62.5 ± 2.7 |
| boundary +2 | 0.14 | 4.3 ± 0.1 | 5.0 ± 0.1 | 4.7 ± 0.5 | 78.4 ± 3.3 | 46.0 ± 2.0 |
| Fixed Pattern | 0.18 | 5.0 ± 0.2 | 5.5 ± 0.2 | 4.9 ± 0.1 | 29.0 ± 0.3 | 20.7 ± 0.9 |
| Llama 3 (32K) | 0.13 | 4.4 ± 0.2 | 5.2 ± 0.1 | 5.8 ± 0.1 | 84.4 ± 1.3 | 62.2 ± 4.0 |
| GPT-4o (200K) | 0.15 | 4.4 ± 0.3 | 5.0 ± 0.1 | 6.3 ± 0.5 | 83.8 ± 1.6 | 60.3 ± 2.7 |
| N-gram vocab | 0.16 | 4.8 ± 0.3 | 5.2 ± 0.4 | 4.7 ± 0.4 | 23.7 ± 5.7 | 15.4 ± 2.0 |
| LZW vocab | 0.24 | 4.5 ± 0.2 | 5.2 ± 0.1 | 4.2 ± 0.6 | 33.9 ± 5.0 | 16.0 ± 4.6 |
| *AUNet (whitespace)* | *0.22* | *6.2 ± 0.6* | *6.8 ± 0.4* | *6.5 ± 1.1* | *71.1 ± 2.9* | *28.3 ± 0.9* |

The single-seed table with 95% confidence intervals for every arm (`tab:parser_ablation_full`) is produced by
`analysis/parser_ablation_100M/scripts/ci_parser_ablation.py`.
