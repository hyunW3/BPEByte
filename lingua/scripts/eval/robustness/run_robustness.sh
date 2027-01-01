#!/bin/bash
# BLT Table 3 robustness rows on the 4 models (1 GPU each, parallel):
#   hellaswag_noise (15 variants -> acc_norm) + phonology_g2p (real PhonologyBench, 5-shot, exact_match)
# Idempotent: skips a model whose evals_noise/results.json exists.
set -u
cd /path/to/workspace/AUNet/lingua
source .venv/bin/activate
export TMPDIR=/var/tmp
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 RAYON_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
ROOT=/path/to/workspace/AUNet/runs
L=/tmp/run_robustness.log
LIM=2000
TASKS="[hellaswag_noise,phonology_g2p]"
[ "${PHON:-1}" = "0" ] && TASKS="[hellaswag_noise]"
echo "[$(date '+%F %T')] robustness eval: tasks=${TASKS}" | tee -a $L
until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2000{c++} END{print c+0}')" -eq 0 ]; do sleep 30; done

eval_aunet () { local GPU=$1 PORT=$2 RR=$3 CACHE=/var/tmp/rob_$(basename $3)
  [ -f "${RR}/evals_noise/results.json" ] && { echo "skip $(basename $3) (done)" | tee -a $L; return; }
  CUDA_VISIBLE_DEVICES=${GPU} TMPDIR=/var/tmp TORCHINDUCTOR_CACHE_DIR=${CACHE}/i TRITON_CACHE_DIR=${CACHE}/t \
    torchrun --nproc-per-node 1 --master-port ${PORT} -m apps.aunet.eval config=apps/aunet/configs/eval_full_5bench_b200.yaml \
    harness.tasks="${TASKS}" harness.limit=${LIM} \
    ckpt_dir="${RR}/checkpoints/0000180000" dump_dir="${RR}/evals_noise" > "${RR}/evals_noise.log" 2>&1
  echo "[$(date '+%F %T')] DONE noise $(basename ${RR}) exit=$?" | tee -a $L; }

( RR="${ROOT}/llama_1B_dm10"; [ -f "${RR}/evals_noise/results.json" ] && echo "skip llama (done)" | tee -a $L || {
  CACHE=/var/tmp/rob_llama
  CUDA_VISIBLE_DEVICES=0 TMPDIR=/var/tmp TORCHINDUCTOR_CACHE_DIR=${CACHE}/i TRITON_CACHE_DIR=${CACHE}/t \
    torchrun --nproc-per-node 1 --master-port 29890 -m apps.main.eval config=apps/main/configs/eval_llama_1B_b200.yaml \
    harness.tasks="${TASKS}" harness.limit=${LIM} \
    ckpt_dir="${RR}/checkpoints/0000030000" dump_dir="${RR}/evals_noise" > "${RR}/evals_noise.log" 2>&1
  echo "[$(date '+%F %T')] DONE noise llama exit=$?" | tee -a $L; } ) &
eval_aunet 1 29891 "${ROOT}/aunet2_1.3B" &
eval_aunet 2 29892 "${ROOT}/bpebyte_br_bt_online_1.3B" &
eval_aunet 3 29893 "${ROOT}/bpebyte_br_greedy_root_1.3B" &
wait
echo "[$(date '+%F %T')] ROBUSTNESS EVAL COMPLETE" | tee -a $L
