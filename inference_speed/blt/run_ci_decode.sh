#!/bin/bash
# BLT-1B decode with our KV-cache decoder (compile + CUDA graph, blt_graph.CompiledGraphBLT),
# R fresh-process repetitions per threshold of the paper decode protocol (bs1, BOS + 3839 B, teacher-forced
# 256 steps x 3 prompts + 1 warmup), same protocol as ../run_all.sh. Rep 1 also checks per-step logits against
# the released cacheless path on one prompt.
set -u
D="$(cd "$(dirname "$0")" && pwd)"; S="$D"
GPU="${GPU:?set GPU}"; R="${R:-5}"
for r in $(seq 1 "$R"); do
  for th in 1.335442066192627 1.6093749; do
    while [ -n "$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader)" ]; do echo "GPU $GPU busy"; sleep 30; done
    tag=th${th:0:4}_rep$r; chk=$([ "$r" = 1 ] && echo 1 || echo 0); echo "$tag $(date)"
    CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH="${BLT_PYTHONPATH:?set BLT_PYTHONPATH}" HF_HUB_OFFLINE=1 \
      "${PY_BLT:-python}" "$S/check_cached.py" impl=compile_graph threshold=$th check_prompts=$chk \
      OUT=$D/$tag.json > "$D/$tag.log" 2>&1 &
    me=$!
    while kill -0 $me 2>/dev/null; do
      for p in $(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader | grep -vx "$me"); do echo "$tag: pid $p at $(date)" >> "$D/cotenant.log"; done
      sleep 10
    done
    wait $me; echo "$tag exit $?"; grep "^\[check\|^\[decode" "$D/$tag.log"
  done
done
echo ALLDONE
