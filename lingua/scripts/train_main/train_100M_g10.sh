#!/usr/bin/env bash
# γ=10 scale ladder, 100M rung. Trains the three 100M models of the paper main table (main/main/100M/*_g10).
#
#   bash scripts/train_main/train_100M_g10.sh aunet          # one arm
#   bash scripts/train_main/train_100M_g10.sh all            # aunet -> llama -> rg sequentially
#   AUNET_ROOT=/path/to/home/AUNet GPUS=0,1,2,3 bash ... all   # other node/GPU
#   SMOKE=0 bash ... rg                                      # skip 25-step smoke
#
# steps / warmup are taken as-is from the config saved with the checkpoint (main/main/100M/<arm>_100M_g10/config.yaml);
# they differ from the repo yaml defaults, so they must be passed as overrides.
# At this scale warmup is 10% of steps for all three arms, so unlike 300M nothing needs fixing
# (llama only reduced steps from the yaml 8800/440 to 4400, which happened to give 10%).
# Output: $AUNET_ROOT/runs/cmp_g10/<arm>_100M   (evaluation: eval_scaling/)
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/_g10_lib.sh"

G10_ORDER=(aunet llama rg)
declare -A ARMS=(
  # arm   train_module|train_config|eval_module|eval_config|overrides|dump name
  [aunet]="apps.aunet.train|apps/aunet/configs/aunet_100M_word_g10.yaml|apps.aunet.eval|$EC_BYTE|steps=3344 optim.warmup=334|aunet_100M"
  [llama]="apps.main.train|apps/main/configs/llama_100M_overtrain.yaml|apps.main.eval|$EC_LLAMA|steps=4400 optim.warmup=440|llama_100M"
  # Only rg 100M has no training config saved with the checkpoint (it was only copied from another machine). step 3344 is
  # fixed by the checkpoint number; warmup 334 assumes 10% like aunet at the same scale. Verify when retraining.
  [rg]="apps.aunet.train|apps/aunet/configs/bpebyte_100M_v4_root_greedy.yaml|apps.aunet.eval|$EC_BYTE|steps=3344 optim.warmup=334|rg_100M"
)

g10_main 100M "$@"
