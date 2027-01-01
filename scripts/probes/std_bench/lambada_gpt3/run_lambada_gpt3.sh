#!/bin/bash
# run_std_bench.sh for the LAMBADA cloze tasks (tab:lambada_gpt3): same environments and output layout,
# but scores through std_bench_lambada.py, which enables lambada_openai_gpt3 / lambada_gpt3_answer.
#   SHOT=5 TASKS=lambada_openai_gpt3 SUFFIX=gpt3 bash run_lambada_gpt3.sh bpebyte_1.3b      # (a) cloze, all 5,153 items
#   SHOT=5 LIMIT=1000 TASKS=lambada_gpt3_answer bash run_lambada_gpt3.sh blt_1b            # (b) "Answer:" separator
set -euo pipefail
MODEL=${1:?usage: run_std_bench.sh MODEL}
H=$(cd "$(dirname "$0")" && pwd); D=$(cd "$H/.." && pwd)    # D = scripts/probes/std_bench
A=${AUNET_ROOT:-/path/to/workspace/AUNet}
LINGUA=${AUNET_LINGUA:-$A/lingua}
SHOT=${SHOT:-0}; SEED=${SEED:-1234}; GPU=${GPU:-2}; B=${B:-10000}; BSEED=${BSEED:-0}
TASKS=${TASKS:-"hellaswag arc_easy arc_challenge piqa winogrande boolq mmlu_text"}
FAM=${FAMILY:-$(python3 "$D/models.py" family "$MODEL")}
[ -n "$FAM" ] || { echo "unknown model $MODEL (python3 $D/models.py list), or set CKPT + FAMILY"; exit 1; }
OUT=${OUT:-$A/reports/std_bench/$MODEL}
TAG=ds${SHOT}_seed${SEED}${LIMIT:+_limit$LIMIT}${SUFFIX:+_$SUFFIX}
mkdir -p "$OUT"

export CUDA_VISIBLE_DEVICES=$GPU AUNET_ROOT=$A AUNET_LINGUA=$LINGUA EVAL_SUITE=${EVAL_SUITE:-/path/to/workspace/eval_suite}
export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1
case $FAM in
  blt)
    W=$A/runs/ext_ci
    PY=/path/to/workspace/venvs/vllm011/bin/python
    export PYTHONPATH=$W/extra_site:$W/blt_official ;;
  hnet)
    PY=${HNET_PYTHON:-/path/to/home/miniconda3/envs/spacebyte/bin/python}
    export HNET_REPO=${HNET_REPO:-/path/to/workspace/hnet} ;;
  lingua_main|lingua_aunet)
    VENV=$LINGUA/.venv; PY=$VENV/bin/python
    NV=$VENV/lib/python3.12/site-packages/nvidia
    export LD_LIBRARY_PATH="$(ls -d $NV/*/lib 2>/dev/null | paste -sd: -):${LD_LIBRARY_PATH:-}"
    export PYTHONPATH=$LINGUA
    cd "$LINGUA" ;;
  *) echo "unknown family $FAM"; exit 1 ;;
esac

"$PY" "$H/std_bench_lambada.py" --model "$MODEL" ${CKPT:+--ckpt "$CKPT" --family "$FAM"} ${MAX_TOKENS:+--max_tokens "$MAX_TOKENS"} \
  --num_fewshot "$SHOT" --seed "$SEED" --tasks $TASKS ${LIMIT:+--limit "$LIMIT"} \
  --out "$OUT/$TAG.json" 2>&1 | tee "$OUT/$TAG.log"

python3 "$D/std_bench_bootstrap.py" "$OUT/$TAG.json" --B "$B" --seed "$BSEED" \
  --out "$OUT/${TAG}_ci.json" | tee "$OUT/${TAG}_ci.md"
