#!/bin/bash
# Score the needle variants with the S-NIAH scorer (score_items.py, teacher-forced greedy exact match).
#   items.jsonl    (letters32, digits32, uuid_space, hex32_sp4)        -> out/<family>.jsonl
#   items_v2.jsonl (tok4, rand4, rand4x4, rand4x5, tok4x11)            -> out/<family>_v2.jsonl
# Original run: AU-Net then Transformer on one GPU, BPEByte on a second GPU (GPU_A / GPU_B).
# Usage: AUNET_ROOT=<data root> bash scripts/niah/needle_variants/run_needle_variants.sh
R=$(cd "$(dirname "$0")/../../.." && pwd)                       # repository root
A=${AUNET_ROOT:-$R}
cd "$R/lingua"; export PYTHONPATH=$PWD AUNET_ROOT=$A; source "$R/scripts/probes/patch_stats/env.sh"
O=$A/reports/niah/needle_variants; mkdir -p "$O/out"
S=$R/analysis/sniah_repetitive/scripts/score_items.py
GPU_A=${GPU_A:-0}; GPU_B=${GPU_B:-1}
run() {  # family gpu items suffix
  CUDA_VISIBLE_DEVICES=$2 .venv/bin/python "$S" --family "$1" --items "$O/$3" --out "$O/out/$1$4.jsonl" > "$O/out/$1$4.log" 2>&1
  echo "$1$4 exit=$?" >> "$O/out/done.log"
}
for V in "items.jsonl:" "items_v2.jsonl:_v2"; do
  I=${V%%:*}; X=${V#*:}
  (run aunet "$GPU_A" "$I" "$X"; run llama "$GPU_A" "$I" "$X") &
  run bpebyte "$GPU_B" "$I" "$X" &
  wait
done
echo DONE >> "$O/out/done.log"
