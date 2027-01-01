#!/bin/bash
# Robustness of the three 1.3B paper models, following the paper-table protocol exactly (revised 2026-10-07).
#
#   bash scripts/eval/robustness/queue_robustness_paper.sh [out_dir] [gpus] [arms]
#     out_dir default $L/runs/robustness_paper4task, gpus default 0,1,2,3, arms default "llama aunet bpebyte"
#   env: LIMIT (default 2000; lower it for smoke tests), STAGES (default "noise_pbp typo despace leet")
#
# Protocol (same as AUNet/scripts/probes/paper_robustness_tables.py):
#   Tasks    HellaSwag / ARC-Easy / ARC-Challenge / PIQA, limit 2000 (ARC-C 1,172 and PIQA 1,838 use all items).
#           BoolQ excluded from every axis (yes/no choices cannot be perturbed).
#   Perturb  Noise/Typo/Despace/Leet perturb both context and choices (both). PBP leaves the choices untouched.
#   seed    per-item seed derived from harness.numpy_random_seed=1234: perturbations are identical however tasks are grouped.
#
# Each arm runs the four stages in separate processes. Packing many perturbed tasks into one process
# accumulates memory from flex_attention block-mask recompiles -> OOM (see comment in eval_noise.expand_noise_tasks).
#   noise_pbp : clean 4 + <task>_noise (5 strategies x prompt/completion/both = 15 variants; tables use _both only) + pbp_mc
#   typo      : clean 4 + <task>_typoboth (4 edits x char/word = 8 variants)
#   despace   : despace_mc, DESPACE_BITS=1 (per-item bits), DESPACE_PROBS="" (100% endpoint only)
#   leet      : AUNet/scripts/probes/format_mc/run_format_lingua.py, clean + nla_leet_both
# Output: <out>/<stage>/<arm>/results.json (leet: <out>/leet/<arm>/). A stage is skipped if results.json exists.
#
# Mapping to the sources of the existing paper numbers (paths read by the table script):
#   noise_pbp -> runs/robustness_paper1p3b{,_ext}   (run in two passes: HS/ARC-E and ARC-C/PIQA/BoolQ)
#   typo,leet -> runs/robustness_typoleet_both/trio_{typo,leet}_<arm>
#   despace   -> runs/robustness_despace_bits/<arm>
set -u
L="${AUNET_ROOT:?set AUNET_ROOT to the repository root}"
OUT=$(realpath -m "${1:-$L/runs/robustness_paper4task}")   # absolute path, since the runner cd's into lingua/
GPUS=${2:-${GPUS:-0,1,2,3}}
ARMS=${3:-"llama aunet bpebyte"}
LIMIT=${LIMIT:-2000}
STAGES=${STAGES:-"noise_pbp typo despace leet"}
M=$L/main/main/1.3B
T4=hellaswag,arc_easy,arc_challenge,piqa
RUNNER=$L/lingua/scripts/eval/robustness/run_robustness_local.sh
VENV=$L/lingua/.venv
declare -A CK=([llama]=$M/llama_1.8B_paper/checkpoints/0000060000/consolidated
               [aunet]=$M/aunet2_1.3B/checkpoints/0000180000/consolidated
               [bpebyte]=$M/bpebyte_br_greedy_root_1.3B/checkpoints/0000180000/consolidated)
declare -A STEP=([llama]=60000 [aunet]=180000 [bpebyte]=180000)
declare -A BASE=([llama]=apps/main/configs/eval_robustness_llama_paper4.yaml
                 [aunet]=apps/aunet/configs/eval_robustness_aunet2_paper4.yaml
                 [bpebyte]=apps/aunet/configs/eval_robustness_bpebyte_paper4.yaml)
declare -A APP=([llama]=apps.main.eval [aunet]=apps.aunet.eval [bpebyte]=apps.aunet.eval)
mkdir -p "$OUT/cfg" "$OUT/logs"
say(){ echo "$(date '+%F %T') $*" | tee -a "$OUT/queue.log"; }

mkcfg(){  # arm stage -> $OUT/cfg/<stage>_<arm>.yaml (name/generator follow the arm's default config)
  "$VENV/bin/python" - "$L/lingua/${BASE[$1]}" "$OUT/cfg/$2_$1.yaml" "$2" "$LIMIT" <<'PY'
import sys, yaml
c = yaml.safe_load(open(sys.argv[1])); stage = sys.argv[3]
T4 = ["hellaswag", "arc_easy", "arc_challenge", "piqa"]
tasks = {"noise_pbp": T4 + [f"{t}_noise" for t in T4] + ["pbp_mc"],
         "typo": T4 + [f"{t}_typoboth" for t in T4],
         "despace": ["despace_mc"],
         "leet": ["despace_mc"]}[stage]          # leet: swap the scorer of the despace_mc sentinel for format_mc
c["name"] = c["name"].split("_robustness")[0] + f"_robustness_paper4_{stage}"
c["harness"].update(limit=int(sys.argv[4]), tasks=tasks, log_samples=stage != "leet")
yaml.safe_dump(c, open(sys.argv[2], "w"), sort_keys=False)
PY
}

stage(){  # arm stage
  local arm=$1 st=$2 o=$OUT/$2/$1
  if [ -f "$o/results.json" ]; then say "skip $st/$arm (results.json exists)"; return; fi
  mkdir -p "$o"; mkcfg "$arm" "$st"
  say "start $st/$arm GPU$GPUS limit=$LIMIT"
  if [ "$st" = leet ]; then
    local g=${GPUS%%,*} NV=$VENV/lib/python3.12/site-packages/nvidia
    ( cd $L/lingua && export LD_LIBRARY_PATH="$(ls -d $NV/*/lib 2>/dev/null | paste -sd: -):${LD_LIBRARY_PATH:-}" && \
      CUDA_VISIBLE_DEVICES=$g PYTHONPATH=$L/lingua FORMAT_ENTRY=${APP[$arm]} FORMAT_ITEMS=$L/reports/format_robustness/items \
        FORMAT_CACHE=$OUT/leet/$arm.cache.jsonl FORMAT_VARIANTS=clean,nla_leet_both FORMAT_TASKS=$T4 \
        MASTER_ADDR=127.0.0.1 MASTER_PORT=$((29950 + g)) RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 \
        "$VENV/bin/python" -u $L/scripts/probes/format_mc/run_format_lingua.py \
          config=$OUT/cfg/leet_$arm.yaml ckpt_dir=${CK[$arm]} dump_dir=$o ) > "$OUT/logs/${st}_$arm.log" 2>&1
  else
    DESPACE_TASKS=$T4 PBP_MC_TASKS=$T4 DESPACE_BITS=1 DESPACE_PROBS="" \
    CFG_OVERRIDE=$OUT/cfg/${st}_$arm.yaml CKPT_DIR=${CK[$arm]} OUT_DIR=$o MASTER_PORT=${MASTER_PORT:-29621} \
      bash "$RUNNER" "$arm" "${STEP[$arm]}" "$GPUS" > "$OUT/logs/${st}_$arm.log" 2>&1
  fi
  say "end   $st/$arm exit=$? results=$([ -f $o/results.json ] && echo yes || echo NO)"
}

for arm in $ARMS; do
  for st in $STAGES; do stage "$arm" "$st"; done
done
say "ALL_DONE"
