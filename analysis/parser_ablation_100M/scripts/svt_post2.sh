#!/usr/bin/env bash
# After each arm in ARMS finishes training: fmha held-out BPB, then downstream (svt_downstream_queue.sh)
# on any idle GPU of GPU_POOL (gpu-node: 0,5,6,7 standing + 3,4 assigned for this ablation).
# Usage: ARMS="rg_off1 rg_off2" setsid nohup ./svt_post2.sh >> logs/post2.log 2>&1 < /dev/null &
set -uo pipefail
S=/path/to/workspace/ablation
PY=/path/to/home/AUNet/lingua/.venv/bin/python
GPU_POOL="${GPU_POOL:-0 3 4 5 6 7}"
ARMS=(${ARMS:-rg_off1 rg_off2})
free_gpu() {   # no `cmd | grep -q` under pipefail (SIGPIPE): compare against a captured list
  local g uuid apps
  apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader) || return 1
  for g in $GPU_POOL; do
    uuid=$(nvidia-smi --query-gpu=uuid --id="$g" --format=csv,noheader) || return 1
    [ -n "$uuid" ] || return 1
    case "$apps" in *"$uuid"*) ;; *) echo "$g"; return 0 ;; esac
  done
  return 1
}
cd "$S/lingua"
pending=("${ARMS[@]}")
while [ ${#pending[@]} -gt 0 ]; do
  rest=()
  for arm in "${pending[@]}"; do
    if [ -f "$S/runs/$arm/.FAILED" ]; then echo "$(date '+%F %T') skip $arm (training FAILED)"; continue; fi
    if [ ! -f "$S/runs/$arm/.DONE" ]; then rest+=("$arm"); continue; fi
    ck="$S/runs/$arm/checkpoints/0000053504"
    until g=$(free_gpu); do sleep 300; done
    [ -d "$ck/consolidated" ] || CUDA_VISIBLE_DEVICES=$g "$PY" -c "from lingua.checkpoint import consolidate_checkpoints; consolidate_checkpoints('$ck')"
    CUDA_VISIBLE_DEVICES=$g "$PY" ../heldout/heldout_fmha.py "$ck/consolidated" ../heldout/bpb_windows.jsonl "$arm" \
      ../heldout/heldout_fmha.jsonl > "$S/heldout/${arm}_fmha.log" 2>&1 \
      && echo "$(date '+%F %T') heldout $arm $(tail -1 "$S/heldout/${arm}_fmha.log")" \
      || echo "$(date '+%F %T') heldout FAILED $arm"
    ( cd "$S" && ARMS="$arm" GPU_POOL="$GPU_POOL" ./svt_downstream_queue.sh )
  done
  pending=("${rest[@]}")
  [ ${#pending[@]} -gt 0 ] && sleep 600
done
echo "$(date '+%F %T') post2 finished"
