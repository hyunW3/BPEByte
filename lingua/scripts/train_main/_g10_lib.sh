#!/usr/bin/env bash
# Shared routines, sourced by train_{100M,300M,760M}_g10.sh. Do not run directly.
#
# The order smoke (25 steps) -> full train (auto-resume) -> deferred eval of the latest checkpoint
# matches the original drivers (originals/). Completion marker: $RUNROOT/_done_g10_<tag>.

: "${AUNET_ROOT:=/path/to/workspace/AUNet}"
ROOT=$AUNET_ROOT
RUNROOT="$ROOT/runs"
GPUS=${GPUS:-0,1,2,3}
NPROC=$(awk -F, '{print NF}' <<<"$GPUS")
PORT=${PORT:-29560}
SMOKE=${SMOKE:-1}
EC_BYTE=apps/aunet/configs/eval_cmp_300M.yaml
EC_LLAMA=apps/main/configs/eval_cmp_300M_llama.yaml

cd "$ROOT/lingua" || { echo "lingua not found: $ROOT/lingua" >&2; exit 2; }
[ -d .venv ] && source .venv/bin/activate
export TMPDIR=${TMPDIR:-/var/tmp} TOKENIZERS_PARALLELISM=false   # /tmp noexec -> torch.compile fails
export CUDA_VISIBLE_DEVICES=$GPUS

g10_log(){ echo "[$(date '+%F %T')] $*"; }

# g10_run <tag> <dumpdir> <train_module> <train_config> <eval_module> <eval_config> [overrides]
g10_run(){
    local TAG=$1 DD=$2 TMOD=$3 TCFG=$4 EMOD=$5 ECFG=$6 TOV=${7:-}
    local SENT="$RUNROOT/_done_g10_${TAG}" CACHE="/var/tmp/g10_${TAG}"
    mkdir -p "$DD"
    if [ -f "$SENT" ]; then g10_log "SKIP $TAG (sentinel)"; PORT=$((PORT+2)); return 0; fi

    if [ "$SMOKE" = 1 ]; then
        g10_log "=== SMOKE $TAG (25 steps) ==="
        TORCHINDUCTOR_CACHE_DIR=$CACHE/i TRITON_CACHE_DIR=$CACHE/t \
            torchrun --nproc-per-node "$NPROC" --master-port $PORT -m "$TMOD" config="$TCFG" $TOV \
            steps=25 checkpoint.dump.every=1000000 eval_milestones="[]" \
            dump_dir=/var/tmp/g10_smoke_$TAG > "$DD/smoke.log" 2>&1
        grep -qE "step: 2[0-4]|step: 25" "$DD/smoke.log" \
            || { g10_log "SMOKE $TAG FAILED — $DD/smoke.log"; return 1; }
        rm -rf /var/tmp/g10_smoke_$TAG
    fi

    g10_log "=== TRAIN $TAG -> $TCFG [$TOV] ==="
    TORCHINDUCTOR_CACHE_DIR=$CACHE/i TRITON_CACHE_DIR=$CACHE/t \
        torchrun --nproc-per-node "$NPROC" --master-port $PORT -m "$TMOD" config="$TCFG" $TOV \
        dump_dir="$DD" 2>&1 | tee -a "$DD/train.log"
    local RC=${PIPESTATUS[0]}
    [ "$RC" -ne 0 ] && { g10_log "TRAIN $TAG FAILED exit=$RC"; return "$RC"; }

    local LATEST
    LATEST=$(ls -1 "$DD/checkpoints" 2>/dev/null | sort -n | tail -1)
    if [ -z "$LATEST" ]; then
        g10_log "EVAL $TAG SKIP — $DD/checkpoints is empty"
    else
        g10_log "=== EVAL $TAG @ $LATEST ==="
        TORCHINDUCTOR_CACHE_DIR=$CACHE/i TRITON_CACHE_DIR=$CACHE/t \
            torchrun --nproc-per-node "$NPROC" --master-port $((PORT+1)) -m "$EMOD" config="$ECFG" \
            ckpt_dir="$DD/checkpoints/$LATEST" dump_dir="$DD/eval_scaling" 2>&1 | tee -a "$DD/eval.log"
    fi
    touch "$SENT"; g10_log "DONE $TAG"; PORT=$((PORT+2))
}

# g10_main <scale> <arm...>  — reads the ARMS associative array (arm -> "tmod|tcfg|emod|ecfg|overrides|dumpname") and runs
g10_main(){
    local scale=$1; shift
    local want=("$@"); [ ${#want[@]} -eq 0 ] && want=(all)
    [ "${want[0]}" = all ] && want=("${G10_ORDER[@]}")
    local a
    for a in "${want[@]}"; do
        local spec=${ARMS[$a]:-}
        [ -z "$spec" ] && { echo "unknown arm: $a (valid: ${G10_ORDER[*]} all)" >&2; exit 2; }
        IFS='|' read -r tmod tcfg emod ecfg tov dump <<<"$spec"
        g10_run "${a}_${scale}" "$RUNROOT/cmp_g10/$dump" "$tmod" "$tcfg" "$emod" "$ecfg" "$tov" || exit 1
    done
    g10_log "G10_${scale}_COMPLETE (${want[*]})"
}
