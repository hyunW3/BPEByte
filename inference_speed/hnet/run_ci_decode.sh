#!/bin/bash
# H-Net 1-stage XL decode, released step() vs CUDA-graph step (hnet_fast.py), R fresh-process repetitions of the
# paper decode protocol (bs1, BOS + 3839 B prompt, teacher-forced 256 steps x 3 prompts + 1 warmup), same protocol as ../run_all.sh.
set -u
D="$(cd "$(dirname "$0")" && pwd)"
GPU="${GPU:?set GPU}"; R="${R:-5}"
for r in $(seq 1 "$R"); do
  while [ -n "$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader)" ]; do echo "GPU $GPU busy"; sleep 30; done
  echo "rep $r $(date)"
  CUDA_VISIBLE_DEVICES=$GPU HNET_REPO="${HNET_REPO:?set HNET_REPO}" "${PY_HNET:-python}" \
    "$D/hnet_fast.py" prefill=0 OUT=$D/rep$r.json > "$D/rep$r.log" 2>&1 &
  me=$!
  while kill -0 $me 2>/dev/null; do
    for p in $(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader | grep -vx "$me"); do echo "rep$r: pid $p at $(date)" >> "$D/cotenant.log"; done
    sleep 10
  done
  wait $me; echo "rep $r exit $?"; grep "^\[" "$D/rep$r.log"
done
