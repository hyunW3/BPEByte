#!/usr/bin/env bash
# γ=10 scale ladder, 760M rung. Trains the three 760M models of the paper main table (main/main/760M/*).
#
#   bash scripts/train_main/train_760M_g10.sh aunet          # one arm (~2 days)
#   bash scripts/train_main/train_760M_g10.sh all            # aunet -> rg -> llama sequentially
#   AUNET_ROOT=... GPUS=0,1,2,3 bash ... all
#
# aunet's config is already γ10 (60600 steps), so no override; rg/llama extend the existing 760M config
# to γ10 via steps/warmup overrides (same values as originals/b200_g10_760M.sh).
# Output: $AUNET_ROOT/runs/cmp_g10/<arm>_760M   (evaluation: eval_scaling/)
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/_g10_lib.sh"

G10_ORDER=(aunet rg llama)
declare -A ARMS=(
  # arm   train_module|train_config|eval_module|eval_config|overrides|dump name
  [aunet]="apps.aunet.train|apps/aunet/configs/aunet_760M_word_g10.yaml|apps.aunet.eval|$EC_BYTE||aunet_760M"
  [rg]="apps.aunet.train|apps/aunet/configs/bpebyte_root_greedy_760M_b200.yaml|apps.aunet.eval|$EC_BYTE|steps=60600 optim.warmup=6060|rg_760M"
  [llama]="apps.main.train|apps/main/configs/llama_760M_b200.yaml|apps.main.eval|$EC_LLAMA|steps=26600 optim.warmup=2660|llama_760M"
)

g10_main 760M "$@"
