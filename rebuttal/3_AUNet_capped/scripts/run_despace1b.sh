#!/bin/bash
# 1B AUNet Despace with an inference-time patch cap (no retraining), paper protocol:
# eval_robustness_aunet2_paper4.yaml, harness.tasks=[despace_mc], limit 2000, DESPACE_FULL/ANSWER=1, DESPACE_BITS=1.
#   run_despace1b.sh <J from make_cap_1b.sh> <out dir> <paper consolidated dir>     (4 GPUs)
J=$1; O=$2; C=$3; HERE="$(cd "$(dirname "$0")" && pwd)"; A=${AUNET_ROOT:-$(cd "$HERE/../../.." && pwd)}; PY=${PY:-python}
cd $J/lingua_cap; export PYTHONPATH=$PWD
export DESPACE_TASKS=hellaswag,arc_easy,arc_challenge,piqa DESPACE_FULL=1 DESPACE_ANSWER=1 DESPACE_BITS=1 DESPACE_PROBS=""
mkdir -p $O
run(){  # gpu tag ckpt
  mkdir -p $O/$2
  CUDA_VISIBLE_DEVICES=$1 $PY -m torch.distributed.run --nproc-per-node 1 --master-port $((29640 + $1)) -m apps.aunet.eval \
    config=apps/aunet/configs/eval_robustness_aunet2_paper4.yaml "harness.tasks=[despace_mc]" ckpt_dir=$3 dump_dir=$O/$2 \
    harness.include_path=$J/lingua_cap/eval_tasks > $O/$2.log 2>&1; echo "$2 exit=$?" >> $O/done.log; }
( run 0 base $C; run 0 wcap8 $J/ck1b/aunet1b_wcap8/consolidated ) &
run 1 bcap10 $J/ck1b/aunet1b_bcap10/consolidated &
run 2 bcap9 $J/ck1b/aunet1b_bcap9/consolidated &
run 3 wcap9 $J/ck1b/aunet1b_wcap9/consolidated &
wait; echo ALL_DONE >> $O/done.log
