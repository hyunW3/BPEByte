# Per-task downstream accuracy with 95% CIs

Reproduces `tab:downstream_0shot`, `tab:downstream_3shot`, `tab:downstream_5shot`.

```bash
python scripts/probes/downstream_per_task/ci_downstream_per_task.py reports/ci_main_table/downstream_per_task_ci.json
```

Item-level bootstrap (B = 2000, seed 0, percentile CI), one task at a time, plus the multi-task averages
(every task resampled per draw). Uses `scripts/probes/ci_main_table.py` for loading:
HellaSwag / ARC-E / ARC-C / PIQA / WinoGrande from the per-item reruns (`runs/downstream_ci/<model>_<k>shot`,
`reports/ext_ci/<model>/ds<k>.json`), LAMBADA from `scripts/probes/std_bench` runs
(`reports/std_bench/<model>/ds<k>_seed1234_lambada.json`), BLT cells beyond its 4,096-byte context from the
left-truncated reruns (`reports/ext_ci/blt_official/fill_ds<k>_<task>.json`). BoolQ / MMLU of the matched models
are rebuilt from the reported accuracy and item count (exact for a single-model CI).
