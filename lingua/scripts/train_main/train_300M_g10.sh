#!/usr/bin/env bash
# γ=10 scale ladder, 300M rung. Trains the three 300M models of the paper main table (main/main/300M/*_g10).
#
#   bash scripts/train_main/train_300M_g10.sh aunet          # one arm
#   bash scripts/train_main/train_300M_g10.sh all            # aunet -> llama -> rg sequentially
#   AUNET_ROOT=/path/to/home/AUNet GPUS=0,1,2,3 bash ... all   # other node/GPU
#   SMOKE=0 bash ... rg                                      # skip 25-step smoke
#
# steps come from the config saved with the checkpoint (main/main/300M/<arm>_300M_g10/config.yaml).
# warmup is **fixed to 10%**, unlike the original runs: they overrode only steps and left the yaml
# warmup, so it dropped to llama 440 (=3.4%), rg 400 (=4.0%) (5%/6% relative to the yaml).
# That was a missing override, not an intended setting, so here we use 10% like the other scales.
#   -> Retraining with this script will not exactly reproduce the published 300M numbers. See README.
# Output: $AUNET_ROOT/runs/cmp_g10/<arm>_300M   (evaluation: eval_scaling/)
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/_g10_lib.sh"

G10_ORDER=(aunet llama rg)
declare -A ARMS=(
  # arm   train_module|train_config|eval_module|eval_config|overrides|dump name
  [aunet]="apps.aunet.train|apps/aunet/configs/aunet_300M_word.yaml|apps.aunet.eval|$EC_BYTE|steps=9900 optim.warmup=990|aunet_300M"
  # warmup: changed from original run 440 -> 1300 (10%)
  [llama]="apps.main.train|apps/main/configs/llama_300M.yaml|apps.main.eval|$EC_LLAMA|steps=13000 optim.warmup=1300|llama_300M"
  # warmup: changed from original run 400 -> 990 (10%)
  [rg]="apps.aunet.train|apps/aunet/configs/bpebyte_300M_v4_root_greedy.yaml|apps.aunet.eval|$EC_BYTE|steps=9900 optim.warmup=990|rg_300M"
)

g10_main 300M "$@"
