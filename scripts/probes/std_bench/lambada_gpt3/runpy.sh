#!/bin/bash
# run a python script in the lingua venv with the std_bench environment (GPU via $GPU, default none)
H=$(cd "$(dirname "$0")" && pwd); R=$(cd "$H/../../../.." && pwd)        # repository root
A=${AUNET_ROOT:-$R}; LINGUA=${AUNET_LINGUA:-$R/lingua}
VENV=$LINGUA/.venv
NV=$VENV/lib/python3.12/site-packages/nvidia
export LD_LIBRARY_PATH="$(ls -d $NV/*/lib 2>/dev/null | paste -sd: -):${LD_LIBRARY_PATH:-}"
export PYTHONPATH=$LINGUA AUNET_ROOT=$A AUNET_LINGUA=$LINGUA
export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=${GPU:-}
S=$(cd "$(dirname "$1")" && pwd)/$(basename "$1"); shift
cd "$LINGUA"
exec $VENV/bin/python "$S" "$@"
