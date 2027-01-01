#!/usr/bin/env bash
# Train one 100M parser-ablation run on 2 GPUs (bs 12 x grad-acc 2 x 2 GPUs = 48 x 8,192 B, 53,504 steps).
# Keep 2 GPUs: the data loader gives each rank its own chunk file, so a different GPU count changes the data.
#   GPUS=0,1 PORT=29771 ./train.sh <run> [extra overrides...]     (config: <configs dir>/<run>.yaml)
# Environment: AUNET_ROOT, PY, CFG_DIR (default ../configs), L (code tree; default = the 100M snapshot;
#   AUNet cap arms: a tree patched by 3_AUNet_capped/patch_maxlen.py).
# Paths inside the configs: /path/to/home/AUNet/{data,tokenizer} and /path/to/workspace/ablation/{runs,tokenizer_extra}.
set -euo pipefail
RUN="$1"; shift
HERE="$(cd "$(dirname "$0")" && pwd)"
AUNET_ROOT=${AUNET_ROOT:-$(cd "$HERE/../../.." && pwd)}
L=${L:-$AUNET_ROOT/analysis/parser_ablation_100M/lingua_snapshot}
CFG_DIR=${CFG_DIR:-$HERE/../configs}
GPUS="${GPUS:-0,1}"; PORT="${PORT:-29771}"; PY=${PY:-python}
NPROC=$(( $(echo "$GPUS" | tr -cd , | wc -c) + 1 ))
cd "$L"
export TMPDIR="${TMPDIR:-/tmp}"
CUDA_VISIBLE_DEVICES="$GPUS" exec "$PY" -m torch.distributed.run --nproc-per-node "$NPROC" --master-port "$PORT" \
  -m apps.aunet.train "config=$CFG_DIR/$RUN.yaml" "$@"
