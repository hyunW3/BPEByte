#!/bin/bash
# BLT-1B prefill with torch.compile only (paper geometry: one batch of 18 x 4096 B, no bucketing), official code and
# weights, R fresh-process repetitions per threshold, same protocol as ../run_all.sh. Timing covers entropy model +
# patcher + BLT forward (warmup 14 + 30). Decode is unchanged (released cacheless path).
set -u
D="$(cd "$(dirname "$0")" && pwd)"
GPU="${GPU:?set GPU}"; R="${R:-5}"
for r in $(seq 1 "$R"); do
  for th in 1.335442066192627 1.6093749; do
    while [ -n "$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader)" ]; do echo "GPU $GPU busy"; sleep 30; done
    tag=th${th:0:4}_rep$r; echo "$tag $(date)"
    CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH="${BLT_PYTHONPATH:?set BLT_PYTHONPATH}" HF_HUB_OFFLINE=1 \
      "${PY_BLT:-python}" "$D/blt_prefill_opt.py" threshold=$th buckets=18 compile=compile \
      OUT=$D/$tag.json > "$D/$tag.log" 2>&1 &
    me=$!
    while kill -0 $me 2>/dev/null; do
      for p in $(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader | grep -vx "$me"); do echo "$tag: pid $p at $(date)" >> "$D/cotenant.log"; done
      sleep 10
    done
    wait $me; echo "$tag exit $?"; grep "^\[compile" "$D/$tag.log"
  done
done
echo ALLDONE
