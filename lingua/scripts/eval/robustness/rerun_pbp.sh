#!/bin/bash
# Re-run the PBP suite (pbp + corpus-scale pbp_mc over arc_easy/arc_challenge/hellaswag) on ALL 4
# models with the UPDATED eval_pbp_mc.py. The previous evals_pbp/results.json were produced with the
# old 10-item curated pbp_mc and have been moved aside. Cache-backed (seg_cache/<model>.pkl).
# Util-stacking: launches onto a GPU that is idle/low-util with memory + slot headroom, pausing when
# the box is CPU-saturated. Coexists safely with a draining autoscaler (both gate on util/mem).
set -u
cd /path/to/workspace/AUNet/lingua
source .venv/bin/activate
export TMPDIR=/var/tmp OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 RAYON_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
ROOT=/path/to/workspace/AUNet/runs
L=/tmp/rerun_pbp.log
NCORES=$(nproc --all)
UTIL_LO=${UTIL_LO:-50}
MAXPER=${MAXPER:-2}
MEMCAP=${MEMCAP:-130000}
LOAD_CAP=$(awk -v n=$NCORES 'BEGIN{print int(n*0.9)}')

declare -A M=(
 [llama]="apps.main.eval|apps/main/configs/eval_llama_1B_b200.yaml|${ROOT}/llama_1B_dm10/checkpoints/0000030000"
 [aunet2]="apps.aunet.eval|apps/aunet/configs/eval_full_5bench_b200.yaml|${ROOT}/aunet2_1.3B/checkpoints/0000180000"
 [onlinebt]="apps.aunet.eval|apps/aunet/configs/eval_full_5bench_b200.yaml|${ROOT}/bpebyte_br_bt_online_1.3B/checkpoints/0000180000"
 [rootgreedy]="apps.aunet.eval|apps/aunet/configs/eval_full_5bench_b200.yaml|${ROOT}/bpebyte_br_greedy_root_1.3B/checkpoints/0000180000"
)
declare -A DIR=( [llama]=llama_1B_dm10 [aunet2]=aunet2_1.3B [onlinebt]=bpebyte_br_bt_online_1.3B [rootgreedy]=bpebyte_br_greedy_root_1.3B )
TASKS="[pbp,pbp_mc]"; DUMP=evals_pbp
QUEUE=(llama aunet2 onlinebt rootgreedy)

declare -A JPIDS=( [0]="" [1]="" [2]="" [3]="" )
done_job(){ [ -f "${ROOT}/${DIR[$1]}/${DUMP}/results.json" ]; }
util(){ local u1 u2; u1=$(nvidia-smi -i $1 --query-gpu=utilization.gpu --format=csv,noheader,nounits|tr -dc 0-9); sleep 1; u2=$(nvidia-smi -i $1 --query-gpu=utilization.gpu --format=csv,noheader,nounits|tr -dc 0-9); echo $(( (${u1:-0}+${u2:-0})/2 )); }
memused(){ nvidia-smi -i $1 --query-gpu=memory.used --format=csv,noheader,nounits|tr -dc 0-9; }
live(){ local g=$1 out=""; for p in ${JPIDS[$g]}; do kill -0 $p 2>/dev/null && out="$out $p"; done; JPIDS[$g]="$out"; echo $(echo $out|wc -w); }

launch(){ local gpu=$1 m=$2 port=$3
  IFS='|' read -r mod cfg ckpt <<< "${M[$m]}"
  local rr="${ROOT}/${DIR[$m]}" cache="/var/tmp/rp_${m}"
  echo "[$(date '+%F %T')] launch ${m}:pbp on GPU${gpu} port ${port}" | tee -a $L
  CUDA_VISIBLE_DEVICES=${gpu} TMPDIR=/var/tmp REGEX_SEG_CACHE="${ROOT}/seg_cache/${m}.pkl" \
    TORCHINDUCTOR_CACHE_DIR=${cache}/i TRITON_CACHE_DIR=${cache}/t \
    torchrun --nproc-per-node 1 --master-port ${port} -m ${mod} config=${cfg} \
    harness.tasks="${TASKS}" ckpt_dir="${ckpt}" dump_dir="${rr}/${DUMP}" > "${rr}/${DUMP}.log" 2>&1 &
  JPIDS[$gpu]="${JPIDS[$gpu]} $!"
}

echo "[$(date '+%F %T')] rerun_pbp start: queue=${QUEUE[*]} cores=$NCORES load_cap=$LOAD_CAP" | tee -a $L
pc=0
while :; do
  nq=(); for m in "${QUEUE[@]}"; do done_job "$m" && echo "skip $m (done)">>$L || nq+=("$m"); done; QUEUE=("${nq[@]}")
  tot=0; for g in 0 1 2 3; do tot=$((tot+$(live $g))); done
  [ ${#QUEUE[@]} -eq 0 ] && [ $tot -eq 0 ] && break
  load=$(cut -d' ' -f1 /proc/loadavg|cut -d. -f1)
  if [ ${#QUEUE[@]} -gt 0 ] && [ "${load:-0}" -lt "$LOAD_CAP" ]; then
    for g in 0 1 2 3; do
      [ ${#QUEUE[@]} -eq 0 ] && break
      n=$(live $g); [ $n -ge $MAXPER ] && continue
      mu=$(memused $g); [ "${mu:-0}" -ge $MEMCAP ] && continue
      u=$(util $g)
      if [ "$n" -eq 0 ] || [ "${u:-0}" -lt "$UTIL_LO" ]; then
        m=${QUEUE[0]}; QUEUE=("${QUEUE[@]:1}"); pc=$((pc+1)); launch $g "$m" $((29750+pc)); sleep 12
      fi
    done
  fi
  sleep 15
done
echo "[$(date '+%F %T')] RERUN_PBP COMPLETE (all 4 models)" | tee -a $L
