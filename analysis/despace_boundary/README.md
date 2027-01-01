# Despace boundary statistics

Reproduces `tab:despace_ladder` (patching under graded despacing) and `tab:despace_recall_quartiles`
(accuracy change by quartile of per-item cut recall).

```bash
# 1. per-item correctness under Despace (DESPACE_BITS=1 eval of the three 1B models; GPU):
DESPACE_BITS=1 DESPACE_PROBS="" DESPACE_TASKS=hellaswag,arc_easy,arc_challenge,piqa,boolq PBP_MC_TASKS=piqa \
  CKPT_DIR=<consolidated> OUT_DIR=runs/robustness_despace_bits/<model> \
  bash lingua/scripts/eval/robustness/run_robustness_local.sh <model> 0 <gpu>     # -> <model>/results.json
# 2. boundary statistics (CPU, no weights: only params.json of each checkpoint is read)
cd lingua
PYTHONPATH=. DESPACE_TASKS=hellaswag,arc_easy,arc_challenge,piqa DESPACE_FULL=1 \
  python ../analysis/despace_boundary/despace_patch_stats.py --out runs/robustness_despace_bits/patch_stats_both4 \
    --bits runs/robustness_despace_bits --model aunet=<AUNet consolidated> --model bpebyte=<BPEByte consolidated>
# 3. tables (Delta Acc of the ladder from analysis/despace_p_sweep: reports/despace_p_sweep/sweep.json)
python ../analysis/despace_boundary/despace_patch_tables.py <patch_stats.json> <sweep.json> <out_dir>
```

`despace_patch_stats.py` replays the exact (context, continuation) pairs of `apps/aunet/eval_despace_mc.py`
through each checkpoint's own `RegexPool`, and measures patch counts and lengths, cut recall / precision of the
clean boundaries projected onto the space-free byte sequence, and patch-set Jaccard overlap (limit 2,000 items per
task, seed and despace rule of the evaluation). Captions were edited in the paper.
