# Evaluation choices in the main text; robustness on the full sets

**Reviewer question.** Several evaluation choices appear only in the appendix. These are the robustness task
set, the 2,000-item cap on HellaSwag / ARC-Easy, and the exclusion of WinoGrande. They should be stated in the
main text.

The protocol is already in the released configs and changes no reported number. To check that the 2,000-item cap
does not change the conclusions, we also ran the robustness protocol on the full HellaSwag and ARC-Easy sets
(`full_sets/`, last section).

Protocol in the released configs:

| Choice | Where it is set in this release |
|---|---|
| Downstream: HellaSwag, ARC-E, ARC-C, PIQA, WinoGrande (full splits) | `lingua/apps/aunet/configs/eval_full_5bench_b200.yaml` |
| Robustness: HellaSwag, ARC-E, ARC-C, PIQA; `limit: 2000` (ARC-C 1,172 and PIQA 1,838 items are used in full) | `lingua/apps/aunet/configs/eval_robustness_{bpebyte,aunet2}_paper4.yaml`, `scripts/probes/ROBUSTNESS_PAPER.md` |
| Robustness metric: `acc_norm` on HS / ARC, `acc` on PIQA; PBP uses `acc` on every task | `scripts/probes/ROBUSTNESS_PAPER.md` (table generators) |

**Why WinoGrande is excluded from robustness.** lm-eval scores WinoGrande with *partial scoring*
(`lm_eval/tasks/winogrande/preprocess_winogrande.py`). Each option is substituted into the blank inside the
context, and only the shared suffix after the blank is scored:

```
HellaSwag / ARC / PIQA:  context "Question: ... Answer:"                  continuation " <option>"
WinoGrande:              context "... because the <option>"               continuation " is too large."
```

The option is part of the prompt, so the prompt/answer boundary that PBP shifts does not exist. Context-only and
option-only perturbations are not defined the same way as for the other four tasks.

**Why HellaSwag and ARC-Easy are capped at 2,000 items.** Every item is re-scored under many perturbation
variants (for example 5 Noise and 8 Typo variants) for every model. All axes and all models use the same items,
with a deterministic per-item perturbation seed.

## Robustness on the full HellaSwag / ARC-Easy sets (`tab:ctx_only`, bottom)

| Path | Content |
|---|---|
| `full_sets/run_full_hsarce.sh` | the paper robustness protocol with `limit=100000` on HellaSwag (10,042 items) and ARC-Easy (2,376), three matched models, stages `noise_pbp`, `typo`, `despace` |
| `full_sets/full_sets_table.py` | mean \|ΔAcc\| over the four benchmarks with the full-set runs in place of the 2,000-item subsets; per-task table; prefix check |

```bash
export AUNET_ROOT=/path/to/workspace/AUNet
CKPT=<dir with {llama,aunet,bpebyte}/consolidated> OUT=$AUNET_ROOT/runs/robustness_full_hsarce GPUS="0 1 2 3" \
  bash full_sets/run_full_hsarce.sh
python full_sets/full_sets_table.py --full $AUNET_ROOT/runs/robustness_full_hsarce --md full_sets.md
```

Mean |ΔAcc| over HellaSwag / ARC-Easy / ARC-Challenge / PIQA on the full sets (2,000-item subsets in parentheses):

| Model | PBP | Noise | Typo | Despace | Avg |
|---|---:|---:|---:|---:|---:|
| Transformer | 6.37 (6.81) | 22.70 (20.70) | 20.06 (18.78) | 19.07 (17.42) | 17.05 (15.93) |
| AUNet | 0.14 (0.18) | 17.37 (16.19) | 17.55 (16.80) | 26.26 (23.32) | 15.33 (14.12) |
| BPEByte | 0.15 (0.14) | 17.32 (16.21) | 17.25 (16.60) | 18.94 (16.73) | 13.42 (12.42) |

The ordering of the models is the same on the full sets. ARC-Challenge (1,172 items) and PIQA (1,838) are below
the cap and are taken from the paper runs. Prefix check: the first 2,000 items of each full-set Despace run
reproduce the 2,000-item run exactly, except BPEByte on ARC-Easy, where 10 clean and 14 despaced items flip
(despaced accuracy 43.95 vs 43.55) because the items are packed into different batches.
