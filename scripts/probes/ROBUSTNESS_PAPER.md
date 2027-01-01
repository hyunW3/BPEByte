# Robustness evaluation: script locations for the paper's 4-task setting

**Protocol**: HellaSwag / ARC-E / ARC-C / PIQA, limit 2000 per task, perturbation seed 1234, both context and choices perturbed.
BoolQ was excluded from **all axes (including PBP)** on 2026-10-06 (yes/no choices cannot be perturbed).
All five axes use the same item set: HS 2000 / ARC-E 2000 / ARC-C 1172 / PIQA 1838.
The raw PBP and Despace runs also contain BoolQ results, but they are not used in the tables.

**Metrics**: `acc_norm` for HellaSwag/ARC, `acc` for PIQA, `acc` for all of PBP.
The axis value is the |Δ| of the 4-task mean (perturbed − clean).

## Table generation

`scripts/probes/paper_robustness_tables.py --overleaf paper`
→ `table_appendix/robustness_detail.tex`, `tables/robustness_category.tex`

## One-shot reproduction (Transformer / AUNet / BPEByte)

`bash lingua/scripts/eval/robustness/queue_robustness_paper.sh [out=runs/robustness_paper4task] [gpus=0,1,2,3] [arms]`
→ `<out>/{noise_pbp,typo,despace,leet}/<arm>/results.json`. 4 tasks, both-side perturbation, seed 1234; same protocol as the individual runs in the table below.
Default configs: `lingua/apps/{main,aunet}/configs/eval_robustness_<arm>_paper4.yaml` (4 tasks). The queue overrides `harness.tasks` per stage and writes `<out>/cfg/<stage>_<arm>.yaml`.
Earlier settings not used in the paper tables (HS/ARC-E + `_ext`, `5task`, B200 pbp/typo, despace_graded) were moved to `configs/robustness_legacy/`.
The table script still reads the existing paths below.

## Per-axis run scripts → result locations

| Axis | Transformer / AUNet / BPEByte | BLT (θ=1.34, 1.61) · H-Net |
|---|---|---|
| Noise (5 strategies, `_both`) | `lingua/scripts/eval/robustness/queue_robustness_paper.sh` (+ `_ext` config) → `run_robustness_local.sh` → `runs/robustness_paper1p3b{,_ext}/<arm>/` | `scripts/probes/ext_ci/run_ext.py --axis noise` → `reports/ext_ci/blt_official/{,t1609_}noise_*.json`, `reports/ext_ci/hnet/noise.json` |
| Typo (typoboth, 4 edits × char/word) | `run_typoleet_both.sh` `trio_typo` → `runs/robustness_typoleet_both/trio_typo_<arm>/` | `run_ext.py --axis typoboth` → `runs/robustness_typoleet_both/blt{1335,1609}_typoboth_*.json`, `hnet_typoboth.json` |
| Despace (`despaceall`, 100% of spaces removed) | `runs/robustness_despace_bits/queue.sh` (`DESPACE_BITS=1 DESPACE_PROBS=""`) → `runs/robustness_despace_bits/<arm>/` | `run_ext.py --axis despace` → `reports/ext_ci/blt_official/{,t1609_}despace.json`, `reports/ext_ci/hnet/despace.json` |
| Leet (`nla_leet_both`) | `run_typoleet_both.sh` `trio_leet` → `scripts/probes/format_mc/run_format_lingua.py` → `runs/robustness_typoleet_both/trio_leet_<arm>/` | `scripts/probes/format_mc/run_format_ext.py` → `blt{1335,1609}_leetboth_*.json`, `hnet_leetboth.json` |
| PBP | `pbp_mc` in `runs/robustness_paper1p3b{,_ext}` | BLT θ=1.34: `reports/robustness_ext/blt_pbp_*.json`. For θ=1.61, Δ=0 by definition |

(Result folders under `runs/` and `reports/` are raw results and are not included.)

- Perturbation code is in `lingua/apps/aunet/eval_{noise,typo_ds,despace_mc,pbp_mc}.py`. External models use the same code with seed 1234.
- Checkpoints (paper training runs): `main/main/1.3B/{llama_1.8B_paper@60000, aunet2_1.3B@180000, bpebyte_br_greedy_root_1.3B@180000}`.
- BLT setting: official `bytelatent` path, xformers 512 window, **batch_size=1**.
  The standalone runner is `scripts/probes/blt_robustness_native.py`; for H-Net, `scripts/probes/hnet_robustness.py`.

## Notes

- Typo/Leet run: `bash scripts/probes/run_typoleet_both.sh runs/robustness_typoleet_both "0 1 2 3"` (requires lingua `eval_typo_ds` with typoboth).
- `runs/` is gitignored, so the Despace queue `runs/robustness_despace_bits/queue.sh` is not tracked. It calls a copy of `lingua/run_robustness_local.sh` that existed only at run time (2026-09-28); to rerun, use `lingua/scripts/eval/robustness/run_robustness_local.sh`. The results already exist, so table generation is unaffected.
- Main-table ± CI: Noise/Despace from `reports/ci_main_table/ci_both4.json` (its generating script is not in the repository); Typo/Leet from `reports/ci_main_table/ci_typoleet_both.py` → `ci_typoleet_both.json`.
- The older CI scripts (`robustness_bootstrap_ci.py`, `ci_main_table.py`, `format_mc/robust_metric_table.py`) still use 5 tasks (including BoolQ) and the earlier Typo definition, so they differ from the paper tables.

## Revised paper

- The revised paper reports PBP, Noise, Typo and Despace; the Leet axis is no longer in its tables. The generators
  above still read the Leet runs: `paper_robustness_tables.py` emits a Leet block that the paper tables omit,
  `matched_holm5.py` bootstraps the Leet column but tests and prints only the other seven columns (Holm over 21
  tests), and `boolq_both/make_boolq_table.py` prints no Leet row (`boolq_ctx_ci.py` skips Leet when its runs are absent).
- Context-only perturbations, BoolQ added to the average, and the full HellaSwag / ARC-Easy sets:
  `rebuttal/9_ctx_only_multitask/` and `rebuttal/1_eval_choices_main_text/full_sets/`.
