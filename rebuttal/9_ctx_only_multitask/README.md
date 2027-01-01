# Robustness with context-only perturbations and with BoolQ (`tab:ctx_only`, top)

**Reviewer question.** The main robustness table perturbs the context and the answer options, so a drop can come
from either, and it excludes BoolQ. Does the comparison between BPEByte and AUNet hold when only the context is
perturbed, and when BoolQ is added?

**Answer.** Yes. With only the context perturbed the drops are smaller, but BPEByte remains significantly more
robust than AUNet under Despace and the two models are tied under Noise and Typo, with or without BoolQ. Per
benchmark, no Noise or Typo difference is significant on the four main benchmarks; on BoolQ alone AUNet drops
less under context-only Typo.

## Files

| Path | Content |
|---|---|
| `robust_avg_holm.py` | the top half of the table: mean \|ΔAcc\| of BPEByte and AUNet for {context + options, context only} × {4 benchmarks, + BoolQ}, paired bootstrap test, Holm over Noise / Typo / Despace |
| `ctx_only_holm_per_task.py` | the same test per benchmark (context only) |
| `boolq_ctx_holm.py` | pairwise tests among the matched models on BoolQ (`tab:boolq_robust`) |
| `eval_typo_ds.py` | drop-in for `lingua/apps/aunet/eval_typo_ds.py`: adds `<task>_typoctx` / `<task>_typoopt`, which keep only the context / option edits of `<task>_typoboth` (same seeds) |
| `run_typo_ctx.sh` | context-only Typo runs of the three matched models (builds a patched copy of `lingua/`) |

The bottom half of the table (full HellaSwag / ARC-Easy sets) is in `../1_eval_choices_main_text/full_sets/`.

## Inputs

All other inputs are the per-item results of the main robustness runs (`scripts/probes/ROBUSTNESS_PAPER.md`): the
Noise runs already contain the context-only variants (`*_noise_<strategy>_prompt`), and the Despace runs contain
`despace` (context) next to `despaceall` (context + options). BoolQ, whose options are the labels yes / no, is
always context-only (`scripts/probes/boolq_both/`). First 2,000 items per benchmark, perturbation seed 1234.

## Statistic and test

For each benchmark, Δ_t = perturbed − clean accuracy in points (variants averaged per item); a cell is the mean
over benchmarks of |Δ_t|, as in the main robustness table. Paired item bootstrap (10,000 resamples, seed 0; the
same indices for both models and for the clean / perturbed forms), two-sided p-value, Holm over the three
perturbations within each row. All per-benchmark changes in this table are negative, so the mean of |Δ_t| equals
|mean of Δ_t| here (`--signed-mean` prints the latter).

## Commands

```bash
export AUNET_ROOT=/path/to/workspace/AUNet
bash run_typo_ctx.sh $AUNET_ROOT/runs/robustness_typoleet_region "0 1 2"     # GPU; context-only Typo
python robust_avg_holm.py --out robust_avg_holm.json                          # CPU
python ctx_only_holm_per_task.py --out ctx_only_holm_per_task.json
python boolq_ctx_holm.py --out boolq_ctx_holm.json                            # [--axes noise,typo,despace]
```

## Results

|ΔAcc| in points, BPEByte / AUNet; bold: p_Holm < 0.05.

| Perturbed | Benchmarks | Noise | Typo | Despace |
|---|---|---:|---:|---:|
| Context + options | 4 main | 16.2 / 16.2 | 16.6 / 16.8 | **16.7** / 23.3 |
| | + BoolQ | 13.5 / 13.0 | 14.4 / 14.0 | **13.7** / 21.9 |
| Context only | 4 main | 7.7 / 7.8 | 4.2 / 4.6 | **7.9** / 16.0 |
| | + BoolQ | 6.7 / 6.3 | 4.5 / 4.2 | **6.7** / 16.1 |

- Despace: p_Holm = 0.0003 in every row. Noise / Typo: p_Holm between 0.42 and 1.0.
- The AUNet Despace cell of the second row is 21.946; the paper table prints 22.0.
- BoolQ, context-only Typo, BPEByte vs AUNet: p = 0.0016. Holm over Noise / Typo / Despace gives 0.003; the
  paper quotes 0.005, which is the correction over the three perturbations of an earlier version of the table
  (`--axes noise,typo,leet`).
