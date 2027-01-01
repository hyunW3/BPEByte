#!/bin/bash
# H-Net 1-stage XL prefill, released packed (varlen) path: R fresh-process repetitions of the
# paper protocol (9 x 8192 B DCLM, warmup 8 + 30), same as ../run_all.sh (mask=None).
set -u
D="$(cd "$(dirname "$0")" && pwd)"
GPU="${GPU:?set GPU}"; R="${R:-5}"
for r in $(seq 1 "$R"); do
  while [ -n "$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader)" ]; do echo "GPU $GPU busy"; sleep 30; done
  echo "rep $r $(date)"
  CUDA_VISIBLE_DEVICES=$GPU HNET_REPO="${HNET_REPO:?set HNET_REPO}" OUT=$D/rep$r.json \
    "${PY_HNET:-python}" "$D/bench_ext_hnet.py" models=hnet_1stage_XL packed=1 decode=0 \
    > "$D/rep$r.log" 2>&1 &
  me=$!
  while kill -0 $me 2>/dev/null; do
    for p in $(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader | grep -vx "$me"); do echo "rep$r: pid $p at $(date)" >> "$D/cotenant.log"; done
    sleep 10
  done
  wait $me; echo "rep $r exit $?"; grep "prefill" "$D/rep$r.log"
done
