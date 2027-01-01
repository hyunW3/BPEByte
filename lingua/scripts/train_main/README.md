# train_main — training scripts for the main-table models

Scripts that train the 12 checkpoints (3 families × 4 scales) reproduced by
`scripts/probes/std_bench/repro_recipes.sh`. **One file per scale**; the arm is chosen by argument.

```bash
cd /path/to/workspace/AUNet/lingua
bash scripts/train_main/train_300M_g10.sh aunet     # one arm
bash scripts/train_main/train_300M_g10.sh all       # all three arms sequentially
AUNET_ROOT=/path/to/home/AUNet GPUS=0,1,2,3 bash scripts/train_main/train_760M_g10.sh rg
```

| Scale | Script | arm → config (override) | Output | repro |
|---|---|---|---|---|
| 100M | `train_100M_g10.sh` | `aunet` `aunet_100M_word_g10` (3344/334)<br>`llama` `llama_100M_overtrain` (4400/440)<br>`rg` `bpebyte_100M_v4_root_greedy` (3344/334*) | `runs/cmp_g10/*_100M` → `main/main/100M/*_g10` | `s100M_*` |
| 300M | `train_300M_g10.sh` | `aunet` `aunet_300M_word` (9900/990)<br>`llama` `llama_300M` (13000/**1300**)<br>`rg` `bpebyte_300M_v4_root_greedy` (9900/**990**) | `runs/cmp_g10/*_300M` → `main/main/300M/*_g10` | `s300M_*` |
| 760M | `train_760M_g10.sh` | `aunet` `aunet_760M_word_g10` (config as-is)<br>`rg` `bpebyte_root_greedy_760M_b200` (60600/6060)<br>`llama` `llama_760M_b200` (26600/2660) | `runs/cmp_g10/*_760M` → `main/main/760M/*` | `s760M_*` |
| 1.3B | `train_llama_1.8B_b200.sh`<br>`train_aunet2_1.3B.sh`<br>`train_bpebyte_root_greedy_1.3B.sh` | `llama_1.8B_b200` (60000)<br>`aunet2_1.3B_b200` (180000)<br>`bpebyte_root_greedy_1.3B_b200` (180000) | `main/main/1.3B/{llama_1.8B_paper, aunet2_1.3B, bpebyte_br_greedy_root_1.3B}` | `s1.3B_*` |

Parentheses are `steps/optim.warmup`. **They differ from the repo yaml defaults**, because most γ10 runs were
launched with CLI overrides; the values here are recovered from the
`main/main/<scale>/<arm>_<scale>_g10/config.yaml` saved with each checkpoint.
**Only the bold warmups of 300M llama/rg differ from the original runs**; see below.

\* Only rg 100M has no surviving training config (only the checkpoint was copied from another cluster).
Step 3344 is confirmed by the checkpoint number; warmup 334 applies the 10% rule.

### Why the 300M llama/rg warmup was changed (mismatch with the original runs)

The original runs overrode only `steps` and left the yaml's `optim.warmup` unchanged, so warmup
ended up much shorter than intended. This was a missed override, not a design decision.

| arm | yaml default | original run (checkpoint config) | actual ratio | this script |
|---|---|---|---|---|
| 300M llama | 8800 / 440 (5%) | steps 13000, warmup 440 | 3.4% | **1300 (10%)** |
| 300M rg | 6688 / 400 (6%) | steps 9900, warmup 400 | 4.0% | **990 (10%)** |
| 300M aunet | 9900 / 990 | unchanged | 10% | 990 |
| 100M llama | 8800 / 440 (5%) | steps 4400, warmup 440 | 10% | 440 (no fix needed) |

For 100M llama the steps were **reduced**, so the same omission happened to land at 10%.
All other runs (all of 100M, all of 760M) were already at 10% and were left unchanged.

> **Note**: because of this, retraining llama/rg with `train_300M_g10.sh` will **not exactly reproduce**
> the `s300M_llama` / `s300M_rg` numbers in `repro_recipes.sh`.
> To recover the published numbers exactly, revert to `optim.warmup=440` / `optim.warmup=400`,
> and see also the comment at the top of the script.

## Behavior

`_g10_lib.sh` holds the shared routine (do not run it directly).
smoke 25 steps → full training (auto-resume) → deferred eval of the latest checkpoint, the same order
as the original driver. On completion it leaves a sentinel `$AUNET_ROOT/runs/_done_g10_<arm>_<scale>`
and skips on rerun. `SMOKE=0` skips the smoke run; `GPUS=`, `PORT=`, `AUNET_ROOT=` switch nodes.

The eval configs are `eval_cmp_300M.yaml` (byte) / `eval_cmp_300M_llama.yaml` (BPE), shared across the three scales.

## originals/

The driver scripts that were actually run at the time. The three scripts above are per-scale
reorganizations of these, so look here to check "what was run and how".

- `aunet_g10_driver.sh` — AU-Net 100M→300M→760M sequentially on B200 (source of the `runs/_done_g10_*` sentinels)
- `b200_g10_760M.sh` — rg 760M + llama 760M, launched after the driver above finished 760M
- `run_overtrain_chain.sh` — the overtrain chain on the other cluster (taken from the lingua root on gpu-node)

All three originals hard-code `/path/to/workspace` (former B200 cluster) paths and will not run as-is.
The new scripts substitute `AUNET_ROOT` and run on any node.

## Not here

- `../train/scaling_rg_driver.sh` — covers 100M and 300M, but for the **iso-data 42GB** scaling-law
  study (`runs/cmp_100M`, `runs/cmp_300M`), not the γ10 main table. Kept separate to avoid confusion.
- 1.3B A100×4 retrains (`../train/train_*_a100x4.sh`) — for re-validating the 54k gate, not main-table checkpoints.
