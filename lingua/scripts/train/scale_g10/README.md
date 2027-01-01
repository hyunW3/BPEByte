# γ10 scale-ladder training scripts

Training scripts for the 12 models in the per-scale performance table (γ10, data/model ratio 10). All were trained on DCLM baseline 1.0 with AdamW and a cosine schedule.

| Scale | Model | Script | Config | Checkpoint used in the table (gpu-node) |
|---|---|---|---|---|
| 100M | Llama | `100M/train_llama_100M.sh` | `apps/main/configs/llama_100M_g10.yaml` (new) | `main/main/100M/llama_100M_g10` (step 4400) |
| 100M | AU-Net | `100M/train_aunet_100M.sh` | `apps/aunet/configs/aunet_100M_word_g10.yaml` | `main/main/100M/aunet_100M_g10` (3344) |
| 100M | BPEByte-rg | `100M/train_rg_100M.sh` | `apps/aunet/configs/bpebyte_100M_rg_g10.yaml` (new) | `main/main/100M/rg_100M_g10` (3344) |
| 300M | Llama | `300M/train_llama_300M.sh` | `apps/main/configs/llama_300M_g10.yaml` (new) | `main/main/300M/llama_300M_g10` (13000) |
| 300M | AU-Net | `300M/train_aunet_300M.sh` | `apps/aunet/configs/aunet_300M_word.yaml` | `main/main/300M/aunet_300M_g10` (9900) |
| 300M | BPEByte-rg | `300M/train_rg_300M.sh` | `apps/aunet/configs/bpebyte_300M_rg_g10.yaml` (new) | `main/main/300M/rg_300M_g10` (9900) |
| 760M | Llama | `760M/train_llama_760M.sh` | `apps/main/configs/llama_760M_g10.yaml` (new) | `main/main/760M/llama_760M` (26600) |
| 760M | AU-Net | `760M/train_aunet_760M.sh` | `apps/aunet/configs/aunet_760M_word_g10.yaml` | `main/main/760M/aunet_760M` (60600) |
| 760M | BPEByte-rg | `760M/train_rg_760M.sh` | `apps/aunet/configs/bpebyte_root_greedy_760M_g10.yaml` (new) | `main/main/760M/rg_760M` (60600) |
| 1.3B | Llama | `1.3B/train_llama_1.8B_a100.sh` (existing) | `apps/main/configs/llama_1.8B_a100.yaml` | `main/main/1.3B/llama_1.8B_paper` (60000) |
| 1.3B | AU-Net | `1.3B/train_aunet2_1.3B.sh` (existing) | `apps/aunet/configs/aunet2_1.3B_b200.yaml` | `main/main/1.3B/aunet2_1.3B` (180000) |
| 1.3B | BPEByte-rg | `1.3B/train_bpebyte_root_greedy_1.3B.sh` (existing) | `apps/aunet/configs/bpebyte_root_greedy_1.3B_b200.yaml` | `main/main/1.3B/bpebyte_br_greedy_root_1.3B` (180000) |

Checkpoint paths are relative to `/path/to/workspace/AUNet`. For a summary of training settings (batch, LR, steps, total tokens) and performance, see `reports/std_bench_scale/` (not included) and the scale table in the paper.

## Reused vs. newly created
- **Existing scripts moved as-is (the three 1.3B ones):** the original top-level launchers. They `cd` into absolute paths of the original training servers (B200, A100 ×8). The 1.3B Llama was trained on 8 A100s with ga 8.
- **Existing config, new script only (AU-Net 100M/300M/760M):** the repo config matches the training run.
- **New config (Llama and rg at 100M/300M/760M, 6 files):** the repo config with the same name differs from the training run, so the config dumped at training time was saved as-is. The reasons for the differences are noted in each file's header.
  - The 760M `llama_760M_b200.yaml` and `bpebyte_root_greedy_760M_b200.yaml` were later changed to the bpp101 runs (12,900 / 29,200 steps).
  - The same-named 100M/300M configs carry steps/batch for other data ratios (γ5/γ20).
- **`down_pool: start` was removed from the 100M/300M rg configs.** The option no longer exists in the code, and `start` is the only behavior of the current code (`last_byte` was dropped in a 2026-06 ablation due to a leakage issue).

## Running
```bash
cd lingua
bash scripts/train/scale_g10/760M/train_rg_760M.sh                      # to the config's dump_dir (training-server path)
RUN_DIR=/path/to/workspace/AUNet/runs/g10_rg_760M bash scripts/train/scale_g10/760M/train_rg_760M.sh
bash scripts/train/scale_g10/100M/train_llama_100M.sh data.root_dir=/path/to/workspace/AUNet/data   # extra args are passed to train.py
```
- The new scripts (100M/300M/760M) locate the lingua root from the script's location. Setting `RUN_DIR` overrides `dump_dir` and `checkpoint.path`, and training resumes if that folder already has checkpoints.
- Data/tokenizer paths in the configs are training-server paths (`/path/to/home/AUNet`, `/path/to/workspace`). On another machine, append `data.root_dir=...`, `data.tokenizer.path=...` (Llama), `data.regex.bpe_tokenizer_path=...` (rg).
- GPU count is 4 as originally (8 for the 1.3B Llama only). Running with a different count changes the global batch, so adjust `grad_acc_steps` accordingly.
- All 12 configs were verified to load with the current code's `TrainArgs` (2026-10-01).
- The `name` of the 6 new configs was changed to match the filename. The original run names (e.g. `llama_100M_overtrain`, and `llama_760M_b200` which clashed with bpp101) are kept as comments on the same line (2026-10-01).
- Checkpoints were reorganized into `main/main/<scale>/` on 2026-10-01. The 100M/300M folders carry `_g10` to distinguish them from the scaling-law runs. See `/path/to/workspace/AUNet/main/main/README.md` (not included).
