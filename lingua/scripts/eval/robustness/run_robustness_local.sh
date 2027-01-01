#!/bin/bash
# Robustness evaluation: paper-protocol 4 tasks (HellaSwag/ARC-E/ARC-C/PIQA), local A5000.
#
#   bash scripts/eval/robustness/run_robustness_local.sh <arm> <step> [gpus]
#     arm : llama | bpebyte | aunet
#
# To reproduce the paper tables use queue_robustness_paper.sh (separate process per axis). Called on its own, this runner
# runs every task of the default config (eval_robustness_<arm>_paper4.yaml) in one process.
# despace/pbp_mc targets: DESPACE_TASKS / PBP_MC_TASKS (default 4 tasks). Previous configs: configs/robustness_legacy/.
set -uo pipefail
ARM=${1:?arm required: llama|bpebyte|aunet}
STEP=${2:?step required}
GPUS=${3:-0,1,2,3}
PAD=$(printf "%010d" "$STEP")
L="${AUNET_ROOT:?set AUNET_ROOT to the repository root}"
VENV=$L/lingua/.venv

case "$ARM" in
  llama)   APP=apps.main.eval;  CFG=${CFG:-apps/main/configs/eval_robustness_llama_paper4.yaml};    RUN=llama_1.8B_a100x4 ;;
  bpebyte) APP=apps.aunet.eval; CFG=${CFG:-apps/aunet/configs/eval_robustness_bpebyte_paper4.yaml}; RUN=bpebyte_br_greedy_root_1.3B_a100x4 ;;
  aunet)   APP=apps.aunet.eval; CFG=${CFG:-apps/aunet/configs/eval_robustness_aunet2_paper4.yaml};  RUN=aunet2_1.3B_a100x4 ;;
  *) echo "unknown arm: $ARM"; exit 1 ;;
esac

# Default is the retrained (a100x4) run. Pass CKPT_DIR/OUT_DIR to use any checkpoint as-is (e.g. the paper checkpoints
# main/main/1.3B/*).
CFG=${CFG_OVERRIDE:-$CFG}      # for swapping in e.g. an extended-task config
CK=${CKPT_DIR:-$L/runs/$RUN/checkpoints/$PAD/consolidated}
OUT=${OUT_DIR:-$L/runs/$RUN/robustness_$PAD}
[ -d "$CK" ] || { echo "FATAL: consolidated checkpoint not found: $CK"; exit 1; }
grep -q '/path/to/home/AUNet' $CK/params.json 2>/dev/null && { cp $CK/params.json $CK/params.json.remote_orig; sed -i "s|/path/to/home/AUNet|$L|g" $CK/params.json; }

cd $L/lingua
NV=$VENV/lib/python3.12/site-packages/nvidia
export LD_LIBRARY_PATH="$(ls -d $NV/*/lib 2>/dev/null | paste -sd: -):${LD_LIBRARY_PATH:-}"
export CUDA_VISIBLE_DEVICES=$GPUS
export TRITON_CACHE_DIR=/tmp/tr_rob_$$ TORCHINDUCTOR_CACHE_DIR=/tmp/ti_rob_$$
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$OUT"
# * Single place that unifies the datasets of the four experiments.
# If the caller already set it, respect that value (used by the paper-protocol 5-task comparison run).
export DESPACE_TASKS="${DESPACE_TASKS:-hellaswag,arc_easy,arc_challenge,piqa}"
# The paper-table despace cell is the "100% whitespace removed" endpoint. The default ladder only goes to 10/40/70%,
# so DESPACE_FULL enables the despaceall (=100%) variant. DESPACE_ANSWER creates the arms that also despace
# the choice text (allNN / despaceall).
export DESPACE_FULL=1 DESPACE_ANSWER=1
export PBP_MC_TASKS="${PBP_MC_TASKS:-hellaswag,arc_easy,arc_challenge,piqa}"
# Corpus for the BPC version of PBP (eval_pbp.py). The default path is a stale B200 absolute path, so set it here.
# 6,000 items = 2,000 each of en_space / code_space / zh_char. If missing, it silently falls back to a small curated set
# (load_items resolution order: argument -> $PBP_ITEMS_PATH -> default path -> curated),
# so without setting it the run proceeds with a much smaller sample.
export PBP_ITEMS_PATH="$L/runs/_data/pbp_items.jsonl"
[ -f "$PBP_ITEMS_PATH" ] || echo "WARN: $PBP_ITEMS_PATH not found -> running with curated fallback"
NG=$(awk -F, '{print NF}' <<< "$GPUS")

echo "arm=$ARM step=$STEP gpus=$GPUS"
echo "DESPACE_TASKS=$DESPACE_TASKS  PBP_MC_TASKS=$PBP_MC_TASKS"
echo "PBP_ITEMS_PATH=$PBP_ITEMS_PATH ($(wc -l < "$PBP_ITEMS_PATH" 2>/dev/null || echo 0) items)"
echo "interpreter: $("$VENV/bin/python" -c 'import sys,torch;print(sys.executable,"torch",torch.__version__)' 2>/dev/null | tail -1)"

"$VENV/bin/python" -m torch.distributed.run --nproc-per-node "$NG" --master-port ${MASTER_PORT:-29601} -m $APP \
    config=$CFG ckpt_dir="$CK" dump_dir="$OUT" ${EXTRA:-}
echo "exit=$?"
