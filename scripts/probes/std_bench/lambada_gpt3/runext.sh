#!/bin/bash
# run a python script in the BLT or H-Net environment of run_std_bench.sh: runext.sh blt|hnet script args...
FAM=$1; shift
H=$(cd "$(dirname "$0")" && pwd); R=$(cd "$H/../../../.." && pwd)
A=${AUNET_ROOT:-$R}
export AUNET_ROOT=$A AUNET_LINGUA=${AUNET_LINGUA:-$R/lingua} EVAL_SUITE=${EVAL_SUITE:-$R/eval_suite} HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=${GPU:-}
if [ "$FAM" = blt ]; then
  W=$A/runs/ext_ci; PY=${BLT_PYTHON:-/path/to/workspace/venvs/vllm011/bin/python}
  export PYTHONPATH=$W/extra_site:$W/blt_official
else
  PY=${HNET_PYTHON:-/path/to/home/miniconda3/envs/spacebyte/bin/python}
  export HNET_REPO=${HNET_REPO:-/path/to/workspace/hnet}
fi
exec $PY "$@"
