#!/bin/bash
# The paper robustness protocol (lingua/scripts/eval/robustness/queue_robustness_paper.sh) on the FULL HellaSwag
# (10,042) and ARC-Easy (2,376) sets instead of their first 2,000 items, for the three matched 1B models.
# ARC-Challenge (1,172) and PIQA (1,838) are below the cap, so the paper runs already cover them in full.
#
#   CKPT=<dir with {llama,aunet,bpebyte}/consolidated> OUT=<out dir> GPUS="0 1 ..." bash run_full_hsarce.sh
#
# Jobs = model {llama aunet bpebyte} x stage {noise_pbp typo despace} x task {hellaswag arc_easy}, one process each.
#   noise_pbp : <task> + <task>_noise (the table uses the *_both variants) + pbp_mc (PBP_MC_TASKS=<task>)
#   typo      : <task> + <task>_typoboth
#   despace   : despace_mc (DESPACE_TASKS=<task>, DESPACE_BITS=1, DESPACE_PROBS="", full removal)
# limit=100000 everywhere: the harness, despace_mc and pbp_mc all treat a null limit as 2,000, while an integer
# is capped at the set size. Result: $OUT/<stage>/<model>_<task>/results.json. Re-running skips finished jobs.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
A=${AUNET_ROOT:-$(cd "$HERE/../../.." && pwd)}
L=$A/lingua
PY=${PY:-python}
CKPT=${CKPT:?directory with llama/ aunet/ bpebyte/ consolidated checkpoints}
OUT=${OUT:-$PWD/out_full}
GPUS=${GPUS:-"0 1 2 3"}
LIMIT=${LIMIT:-100000}
export TMPDIR=${TMPDIR:-/tmp} TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
declare -A BASE=([llama]=apps/main/configs/eval_robustness_llama_paper4.yaml
                 [aunet]=apps/aunet/configs/eval_robustness_aunet2_paper4.yaml
                 [bpebyte]=apps/aunet/configs/eval_robustness_bpebyte_paper4.yaml)
declare -A APP=([llama]=apps.main.eval [aunet]=apps.aunet.eval [bpebyte]=apps.aunet.eval)
mkdir -p $OUT/cfg $OUT/locks $OUT/logs
say(){ echo "$(date '+%F %T') $*" >> $OUT/queue.log; }

# heavy first: HellaSwag (10k items) jobs, then ARC-Easy
JOBS=()
for task in ${TASKS:-hellaswag arc_easy}; do
  for st in noise_pbp typo despace; do
    for arm in llama aunet bpebyte; do JOBS+=("$arm:$st:$task"); done
  done
done

mkcfg(){  # arm stage task cfg
  $PY - "$L/${BASE[$1]}" "$4" "$2" "$3" "$LIMIT" "$L/eval_tasks" <<'PY'
import sys, yaml
base, dst, stage, task, limit, inc = sys.argv[1:]
c = yaml.safe_load(open(base))
tasks = {"noise_pbp": [task, f"{task}_noise", "pbp_mc"],
         "typo": [task, f"{task}_typoboth"],
         "despace": ["despace_mc"]}[stage]
c["name"] = c["name"].split("_robustness")[0] + f"_robustness_full_{stage}_{task}"
c["harness"].update(limit=int(limit), tasks=tasks, log_samples=True, include_path=inc)
yaml.safe_dump(c, open(dst, "w"), sort_keys=False)
PY
}

run_job(){  # arm stage task gpu
  local arm=$1 st=$2 task=$3 g=$4 o=$OUT/$2/$1_$3 cfg=$OUT/cfg/$2_$1_$3.yaml ck=$CKPT/$1/consolidated
  local log=$OUT/logs/${st}_${arm}_${task}.log
  mkdir -p $o; mkcfg $arm $st $task $cfg || return 9
  cd $L
  export CUDA_VISIBLE_DEVICES=$g TRITON_CACHE_DIR=$TMPDIR/tr_${st}_${arm}_${task} TORCHINDUCTOR_CACHE_DIR=$TMPDIR/ti_${st}_${arm}_${task}
  DESPACE_TASKS=$task PBP_MC_TASKS=$task DESPACE_BITS=1 DESPACE_PROBS="" DESPACE_FULL=1 DESPACE_ANSWER=1 \
    $PY -m torch.distributed.run --nproc-per-node 1 --master-port $((29800 + g)) \
      -m ${APP[$arm]} config=$cfg ckpt_dir=$ck dump_dir=$o > $log 2>&1
}

worker(){  # gpu
  local g=$1 j arm st task rc
  for j in "${JOBS[@]}"; do
    IFS=: read arm st task <<< "$j"
    [ -f $OUT/$st/${arm}_$task/results.json ] && continue
    mkdir $OUT/locks/${st}_${arm}_$task 2>/dev/null || continue
    say "start [$st $arm $task] GPU$g"
    run_job $arm $st $task $g; rc=$?
    say "end   [$st $arm $task] GPU$g exit=$rc results=$([ -f $OUT/$st/${arm}_$task/results.json ] && echo yes || echo NO)"
    [ -f $OUT/$st/${arm}_$task/results.json ] || rmdir $OUT/locks/${st}_${arm}_$task   # failed -> retried on rerun
  done
  say "worker GPU$g done"
}

say "launch GPUS=$GPUS limit=$LIMIT"
for g in $GPUS; do worker $g & sleep 20; done
wait
say "ALL_DONE"
