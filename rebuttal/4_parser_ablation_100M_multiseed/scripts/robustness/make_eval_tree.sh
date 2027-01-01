#!/bin/bash
# Build the evaluation tree used for the 100M robustness runs:
#   the 100M snapshot code (analysis/parser_ablation_100M/lingua_snapshot) with the perturbation modules of the
#   release lingua/ (the paper's 1B robustness code) and eval_pbp_mc.py with per-item PBP bits (PBP_BITS=1).
#   make_eval_tree.sh <out dir> [--cap]     --cap: also apply ../../../3_AUNet_capped/patch_maxlen.py (AUNet cap arms)
set -euo pipefail
O=$1; HERE="$(cd "$(dirname "$0")" && pwd)"; A=${AUNET_ROOT:-$(cd "$HERE/../../../.." && pwd)}
mkdir -p "$O"; cp -r "$A/analysis/parser_ablation_100M/lingua_snapshot/." "$O/"
for m in eval_noise eval_typo_ds eval_despace_mc eval_visual; do cp "$A/lingua/apps/aunet/$m.py" "$O/apps/aunet/"; done
cp "$HERE/eval_pbp_mc.py" "$O/apps/aunet/eval_pbp_mc.py"
if [ "${2:-}" = "--cap" ]; then python "$HERE/../../../3_AUNet_capped/patch_maxlen.py" "$O/apps/aunet/data/regex_cutting.py"; fi
echo "eval tree ready: $O"
