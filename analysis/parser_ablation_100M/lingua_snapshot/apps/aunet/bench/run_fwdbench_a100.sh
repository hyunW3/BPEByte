#!/usr/bin/env bash
# Idle-gated A100 forward-latency benchmark for the AU-Net 100M model.
# Waits for a CLEAN GPU (so timings aren't distorted by co-tenants), then runs a
# batch-size sweep of bench_model_forward and appends one JSON record per run.
# Drops <host>.DONE when finished so a remote poller can detect completion.
set -u

# Repo + interpreter are host-dependent (override via env): A100 boxes use ~/AUNet/lingua/.venv,
# gpu-node uses ~/AUNet_eval/lingua + the aunet_eval_cu121 conda python.
LINGUA="${LINGUA:-$HOME/AUNet/lingua}"
PY="${PY:-$LINGUA/.venv/bin/python}"
CFG="${CFG:-apps/aunet/configs/bpebyte_100M_v4_root_greedy.yaml}"
SEQ="${SEQ:-8192}"
BSZS="${BSZS:-2 4 8 16}"
PEAK="${PEAK:-312}"                 # A100 bf16 dense peak TFLOP/s
NITERS="${NITERS:-30}"
HOST="$(hostname)"
BDIR="$LINGUA/apps/aunet/bench"
OUT="$BDIR/fwd_result_${HOST}.jsonl"
LOG="$BDIR/fwd_bench_${HOST}.log"
DONE="$BDIR/fwd_bench_${HOST}.DONE"

rm -f "$OUT" "$DONE"
log(){ echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

# An idle GPU for clean timing: low utilization (no compute co-tenant) AND enough free
# memory for the ~3GB job. util is the quality bar; memory just needs to fit.
UTIL_MAX="${UTIL_MAX:-15}"      # %; a GPU below this is compute-idle
FREE_MIN="${FREE_MIN:-25000}"   # MiB free required
pick_gpu(){
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total \
    --format=csv,noheader,nounits 2>/dev/null | awk -F, -v um="$UTIL_MAX" -v fm="$FREE_MIN" '
    { idx=$1+0; u=$2+0; used=$3+0; tot=$4+0; free=tot-used;
      if (u<um && free>fm){ print idx; exit } }'
}

log "=== fwd bench on $HOST === cfg=$CFG seq=$SEQ bszs=[$BSZS]"
log "waiting for an idle A100 (util<${UTIL_MAX}%, free>${FREE_MIN}MiB) ..."
WAITED=0; MAXWAIT=$(( ${MAXWAIT_HRS:-8} * 3600 ))
while :; do
  G="$(pick_gpu)"
  [ -n "$G" ] && { log "picked GPU $G"; break; }
  sleep 30; WAITED=$((WAITED+30))
  if [ "$WAITED" -ge "$MAXWAIT" ]; then
    log "TIMEOUT after ${MAXWAIT}s waiting for an idle GPU; aborting."
    echo "TIMEOUT" > "$DONE"; exit 2
  fi
done

cd "$LINGUA" || { log "cannot cd $LINGUA"; echo "ERR" > "$DONE"; exit 1; }
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader | sed -n "$((G+1))p" | tee -a "$LOG"

for B in $BSZS; do
  log "run bsz=$B seq=$SEQ on GPU $G"
  if CUDA_VISIBLE_DEVICES="$G" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$PY" -m apps.aunet.bench.bench_model_forward \
        config="$CFG" bsz="$B" seq_len="$SEQ" n_iters="$NITERS" warmup=8 \
        peak_tflops="$PEAK" json_out="$OUT" >>"$LOG" 2>&1; then
    log "bsz=$B done"
  else
    log "bsz=$B FAILED (likely OOM or attn kernel; see log)"
  fi
done

log "ALL DONE -> $OUT ($(wc -l < "$OUT" 2>/dev/null) records)"
echo "OK" > "$DONE"
