#!/usr/bin/env bash
# gpu-node (RTX 6000 Ada 48GB) port of svt_train.sh: same 2-GPU layout (bs 12 x ga 2 x 2 GPUs = 48).
set -euo pipefail
ARM="$1"; shift
S=/path/to/workspace/ablation
GPUS="${GPUS:-0,1}"; PORT="${PORT:-29771}"
NPROC=$(( $(echo "$GPUS" | tr -cd , | wc -c) + 1 ))
cd "$S/lingua"
PY=/path/to/home/AUNet/lingua/.venv/bin/python
export TMPDIR="$S/tmp"; mkdir -p "$TMPDIR" "$S/runs/$ARM" "$S/logs"
CUDA_VISIBLE_DEVICES="$GPUS" exec "$PY" -m torch.distributed.run --nproc-per-node "$NPROC" --master-port "$PORT" \
  -m apps.aunet.train "config=$S/configs/$ARM.yaml" "$@"
