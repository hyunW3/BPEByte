#!/bin/bash
# Inference-time patch cap for the paper 1B AUNet (no retraining):
#   <J>/lingua_cap          = the release lingua/ (apps, lingua, eval_tasks) with patch_maxlen.py applied
#   <J>/ck1b/aunet1b_<cap>/consolidated = the paper checkpoint (consolidated.pth symlinked) whose params.json gets
#                             one extra data.regex field: bcap4/bcap9/bcap10 -> max_patch_bytes 4/9/10, wcap4/wcap8/wcap9 -> word_max_chars 4/8/9
#   make_cap_1b.sh <J> <paper aunet2_1.3B/checkpoints/0000180000/consolidated>
set -euo pipefail
J=$1; C=$2; HERE="$(cd "$(dirname "$0")" && pwd)"; A=${AUNET_ROOT:-$(cd "$HERE/../../.." && pwd)}
mkdir -p $J/lingua_cap
cp -r $A/lingua/apps $A/lingua/lingua $A/lingua/eval_tasks $J/lingua_cap/
python $HERE/../patch_maxlen.py $J/lingua_cap/apps/aunet/data/regex_cutting.py
for cap in bcap4:max_patch_bytes:4 bcap9:max_patch_bytes:9 bcap10:max_patch_bytes:10 wcap4:word_max_chars:4 wcap8:word_max_chars:8 wcap9:word_max_chars:9; do
  IFS=: read -r tag key val <<< "$cap"; d=$J/ck1b/aunet1b_$tag/consolidated; mkdir -p $d
  ln -sf $C/consolidated.pth $d/consolidated.pth
  python - "$C/params.json" "$d/params.json" "$key" "$val" <<'PY'
import json, sys
p = json.load(open(sys.argv[1])); p["data"]["regex"][sys.argv[3]] = int(sys.argv[4])
json.dump(p, open(sys.argv[2], "w"), indent=4)
PY
done
echo "ready: $J/lingua_cap, $J/ck1b/*"
