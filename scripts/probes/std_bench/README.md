# std_bench — unified standard-benchmark measurement

All models are scored with **the same lm-eval call**: identical task YAMLs, seed and per-task metric (`run_ext.METRIC`), one process, one GPU.

| File | Role |
|---|---|
| `models.py` | model registry and loaders; each family has its own harness |
| `std_bench.py` | single-seed measurement; saves per-task scores, mean, per-item correctness and a manifest as JSON |
| `std_bench_bootstrap.py` | item-level bootstrap 95% CI; accepts several models at once, and with `--ref` gives paired-difference CIs and p-values |
| `run_std_bench.sh` | picks the interpreter/environment for the family and runs the two steps above (gpu-node paths) |

## Registered models (`python3 models.py list`)

| Name | family | harness | Setting |
|---|---|---|---|
| `blt_1b` | blt | eval_suite `BLTHarness` | official bytelatent, xformers, threshold 1.3354, **batch 1** |
| `hnet_1stage_XL`, `hnet_2stage_XL` | hnet | eval_suite `HNetHarness` | batch 8 (same as `run_ext.py`) |
| `llama_1.3b` | lingua_main | `apps.main.eval.EvalHarnessLM` | paper Transformer, step 60000, max_tokens 4096 |
| `aunet_1.3b` | lingua_aunet | `apps.aunet.eval.EvalHarnessLM` | step 180000, max_tokens 16384 |
| `bpebyte_1.3b` | lingua_aunet | `apps.aunet.eval.EvalHarnessLM` | br_greedy_root, step 180000, max_tokens 16384 |

lingua model settings match the paper's matched evaluation (`runs/robustness_paper1p3b/<arm>/config.yaml`): bf16, temperature 0, other EvalArgs options at defaults.
Unregistered lingua checkpoints are run with `CKPT=<consolidated dir> FAMILY=lingua_main|lingua_aunet`. The generator `max_tokens` defaults to 4096 (lingua_main) / 16384 (lingua_aunet); if the original evaluation differs, match it with `MAX_TOKENS=` (packing changes and per-item results can differ).
To pin a new model, add one line to `MODELS` in `models.py`.

## Running

```bash
D=scripts/probes/std_bench
bash $D/run_std_bench.sh aunet_1.3b                       # 0-shot, seed 1234, full test set, GPU 2
GPU=3 bash $D/run_std_bench.sh blt_1b
SHOT=5 SEED=1234 bash $D/run_std_bench.sh llama_1.3b      # few-shot (seed selects the examples)
LIMIT=500 TASKS="hellaswag piqa" bash $D/run_std_bench.sh bpebyte_1.3b
CKPT=/path/to/consolidated FAMILY=lingua_aunet bash $D/run_std_bench.sh my_run
# Results: reports/std_bench/<model>/ds<shot>_seed<seed>[_limit<N>].{json,log}, *_ci.{json,md}

# Compare several models (runs with the same tasks/limit/shot; paired bootstrap over shared item indices)
python3 $D/std_bench_bootstrap.py reports/std_bench/*/ds0_seed1234.json \
  --ref reports/std_bench/llama_1.3b/ds0_seed1234.json --out reports/std_bench/cmp_ds0.json
```

Default tasks: HellaSwag, ARC-E, ARC-C, PIQA (acc_norm) · WinoGrande, BoolQ (acc) · MMLU-text (acc, 57 subjects combined weighted by item count).

## Reproducibility (checked 2026-10-01)

- **seed:** does not change scores in 0-shot. In few-shot, the seed selects the examples (MMLU-text always uses the first n dev items).
- **Repeating the same setting:** same model, task list, limit and a single GPU give identical per-item results (checked for llama and H-Net). The bootstrap is also identical for the same `--seed`. Exception: H-Net's `lambada_openai` differs on 17–24 of 5,153 items between runs (48.50 / 48.48 / 48.55, 2026-10-05). LAMBADA for AU-Net, BPEByte, both BLTs and llama is identical per item across repeats (`reports/lambada/README.md`, not included).
- **BLT:** requests are processed one at a time, so per-item results are identical even across different task lists, and they match per item the batch-1 results in `reports/blt_batch_invariance` (not included).
- **Caveat for lingua models:** the harness packs several requests into one sequence, so when the co-packed requests change, bf16 numerics change and some items flip. Changing the task list, limit or GPU count can slightly change per-item results. Compared with the paper robustness runs (3 GPUs, run together with noise/typo tasks), 0.5–0.8% of the same 2000 items differ and scores differ by ≤0.2 pt (llama/AU-Net, HellaSwag and ARC-E).
- **manifest:** the result JSON records the code commit and dirty status (diff hash), package versions, GPU, weight SHA256 and the command line. If the lingua working copy is dirty, `repos.lingua.dirty=true`.

## Reproduction recipes (`repro_recipes.sh`)

One block per checkpoint. Each block has the original scores, the checkpoint's local path and original storage location, and a command that runs only that checkpoint, using the same tasks, limit and `max_tokens 16384` as the original evaluation.

```bash
bash scripts/probes/std_bench/repro_recipes.sh list               # 14 checkpoint names
bash scripts/probes/std_bench/repro_recipes.sh s760M_rg           # only 760M BPEByte-rg (GPU 2)
GPU=3 bash scripts/probes/std_bench/repro_recipes.sh r10lr_rg_wsd20
DRY=1 bash scripts/probes/std_bench/repro_recipes.sh s100M_llama  # print the command only
```

Commands inside a block can be copied and run on their own. Example: 760M BPEByte-rg (original scores HS 52.19, ARC-E 55.39, ARC-C 31.48, PIQA 71.44, BoolQ 53.15, WG 54.85)

```bash
CKPT=/path/to/workspace/AUNet/main/main/760M/rg_760M/checkpoints/0000060600/consolidated \
FAMILY=lingua_aunet MAX_TOKENS=16384 TASKS="hellaswag arc_easy arc_challenge piqa boolq winogrande" \
  bash scripts/probes/std_bench/run_std_bench.sh s760M_rg
```

- The two r10lr rows: in the 2026-10-01 reproduction, scores and per-item results were identical to the originals (the original evaluation also used a single GPU).
- γ10 scales: the original evaluation used 4 GPUs on another cluster, so per-item results may differ slightly. Judge by whether scores are within the error margin.
