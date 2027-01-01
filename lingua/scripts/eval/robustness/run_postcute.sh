#!/bin/bash
# Post-CUTE pipeline (new order): wait root_greedy CUTE -> HellaSwag-typo (4 models)
# -> per-doc diagnostic -> GATE(root_greedy promising on typo?) -> [conditional] noisy other-downstream
# -> 760M training chain. Everything runs INLINE so the whole pipeline stays under one process.
set -u
cd /path/to/workspace/AUNet/lingua
source .venv/bin/activate
export TMPDIR=/var/tmp
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 RAYON_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
ROOT=/path/to/workspace/AUNet/runs
L=/tmp/run_postcute.log
LIM=2000
echo "[$(date '+%F %T')] post-CUTE armed; waiting for root_greedy CUTE" | tee -a $L

wait_gpus_free () { until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2000{c++} END{print c+0}')" -eq 0 ]; do sleep 30; done; }

# gate: root_greedy CUTE done + GPUs free
until [ -f "$ROOT/bpebyte_br_greedy_root_1.3B/evals_cute/results.json" ]; do sleep 60; done
wait_gpus_free
echo "[$(date '+%F %T')] CUTE done -> TYPO eval (hellaswag_typo, 4 models)" | tee -a $L

# ---------- generic 4-model eval helper ----------
eval_aunet () {  # gpu port runroot tasks dump
  local GPU=$1 PORT=$2 RR=$3 TASKS=$4 DUMP=$5 CACHE=/var/tmp/pc_$(basename $3)_$5
  CUDA_VISIBLE_DEVICES=${GPU} TMPDIR=/var/tmp TORCHINDUCTOR_CACHE_DIR=${CACHE}/i TRITON_CACHE_DIR=${CACHE}/t \
    torchrun --nproc-per-node 1 --master-port ${PORT} \
    -m apps.aunet.eval config=apps/aunet/configs/eval_full_5bench_b200.yaml \
    harness.tasks="${TASKS}" harness.limit=${LIM} \
    ckpt_dir="${RR}/checkpoints/0000180000" dump_dir="${RR}/${DUMP}" > "${RR}/${DUMP}.log" 2>&1
  echo "[$(date '+%F %T')] DONE $5 $(basename ${RR}) exit=$?" | tee -a $L
}
eval_llama () {  # port tasks dump
  local PORT=$1 TASKS=$2 DUMP=$3 CACHE=/var/tmp/pc_llama_$3
  CUDA_VISIBLE_DEVICES=0 TMPDIR=/var/tmp TORCHINDUCTOR_CACHE_DIR=${CACHE}/i TRITON_CACHE_DIR=${CACHE}/t \
    torchrun --nproc-per-node 1 --master-port ${PORT} \
    -m apps.main.eval config=apps/main/configs/eval_llama_1B_b200.yaml \
    harness.tasks="${TASKS}" harness.limit=${LIM} \
    ckpt_dir="${ROOT}/llama_1B_dm10/checkpoints/0000030000" \
    dump_dir="${ROOT}/llama_1B_dm10/${DUMP}" > "${ROOT}/llama_1B_dm10/${DUMP}.log" 2>&1
  echo "[$(date '+%F %T')] DONE $3 llama exit=$?" | tee -a $L
}

run_four () {  # tasks dump  (llama GPU0, aunet2 GPU1, online-bt GPU2, root_greedy GPU3)
  local TASKS=$1 DUMP=$2
  eval_llama 29870 "$TASKS" "$DUMP" &
  eval_aunet 1 29871 "${ROOT}/aunet2_1.3B"              "$TASKS" "$DUMP" &
  eval_aunet 2 29872 "${ROOT}/bpebyte_br_bt_online_1.3B" "$TASKS" "$DUMP" &
  eval_aunet 3 29873 "${ROOT}/bpebyte_br_greedy_root_1.3B" "$TASKS" "$DUMP" &
  wait
}

# ---------- 1) HellaSwag typo ----------
run_four "[hellaswag,hellaswag_typo]" "evals_typo"
echo "[$(date '+%F %T')] TYPO EVAL COMPLETE" | tee -a $L

# ---------- 2) per-doc diagnostic (root_greedy vs online-bt) ----------
echo "[$(date '+%F %T')] DIAGNOSTIC: boolq/winogrande/piqa log_samples" | tee -a $L
diag () { local GPU=$1 PORT=$2 RR=$3 CACHE=/var/tmp/diag_$(basename $3)
  CUDA_VISIBLE_DEVICES=${GPU} TMPDIR=/var/tmp TORCHINDUCTOR_CACHE_DIR=${CACHE}/i TRITON_CACHE_DIR=${CACHE}/t \
    torchrun --nproc-per-node 1 --master-port ${PORT} -m apps.aunet.eval config=apps/aunet/configs/eval_full_5bench_b200.yaml \
    harness.tasks="[boolq,winogrande,piqa]" harness.limit=500 harness.log_samples=true \
    ckpt_dir="${RR}/checkpoints/0000180000" dump_dir="${RR}/evals_diag" > "${RR}/evals_diag.log" 2>&1
  echo "[$(date '+%F %T')] DONE diag $(basename ${RR})" | tee -a $L; }
diag 0 29880 "${ROOT}/bpebyte_br_bt_online_1.3B" &
diag 1 29881 "${ROOT}/bpebyte_br_greedy_root_1.3B" &
wait
python3 analyze_diag.py >> $L 2>&1 || echo "[$(date '+%F %T')] analyze_diag failed" | tee -a $L

# ---------- 3) GATE: is root_greedy promising on hellaswag-typo? ----------
echo "[$(date '+%F %T')] GATE: root_greedy vs llama/aunet2 on hellaswag_typo_avg" | tee -a $L
python3 - "$ROOT" <<'PY' >> $L 2>&1
import json,os,sys
ROOT=sys.argv[1]
def avg(d):
    try: return json.load(open(f"{ROOT}/{d}/evals_typo/results.json"))["results"]["hellaswag_typo_avg"]["acc_norm,none"]
    except Exception: return None
rg=avg("bpebyte_br_greedy_root_1.3B"); ll=avg("llama_1B_dm10"); au=avg("aunet2_1.3B")
print(f"  hellaswag_typo_avg: root_greedy={rg} llama={ll} aunet2={au}")
ok = (None not in (rg,ll,au)) and rg>ll and rg>=au-0.01   # > llama AND within 1pt of aunet2
open("/tmp/pc_gate","w").write("PASS" if ok else "FAIL")
print("  GATE:", "PASS" if ok else "FAIL")
PY
GATE=$(cat /tmp/pc_gate 2>/dev/null || echo FAIL)

# ---------- 4) conditional: noisy other-downstream ----------
if [ "$GATE" = "PASS" ]; then
  echo "[$(date '+%F %T')] GATE PASS -> noisy other-downstream (boolq/piqa/arc_easy/arc_challenge typo)" | tee -a $L
  wait_gpus_free
  run_four "[boolq,boolq_typo,piqa,piqa_typo,arc_easy,arc_easy_typo,arc_challenge,arc_challenge_typo]" "evals_typo_ds"
  echo "[$(date '+%F %T')] NOISY-DOWNSTREAM COMPLETE" | tee -a $L
else
  echo "[$(date '+%F %T')] GATE FAIL -> skipping noisy other-downstream" | tee -a $L
fi

# ---------- 5) 760M training chain (inline, last) ----------
wait_gpus_free
echo "[$(date '+%F %T')] -> 760M training chain" | tee -a $L
bash scripts/legacy/run_760M_chain.sh
echo "[$(date '+%F %T')] POST-CUTE PIPELINE COMPLETE" | tee -a $L
