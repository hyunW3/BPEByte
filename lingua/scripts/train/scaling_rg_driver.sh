#!/bin/bash
# ============================================================================
# scaling_rg_driver.sh — AUTO-MODE scaling-law builder for BPEByte root_greedy.
# Gated behind the in-flight 2x2 old/new-code ablation (lingua/eval_2x2_core.sh): waits for its
# "EVAL_2X2 COMPLETE" marker + idle GPUs, then trains+evals 6 runs SERIALLY on 4xB200 to fill the
# 100M and 300M rungs (760M & 1.3B already on disk), then runs plot_scaling_rg.py (BPB-vs-compute
# frontier + final-BPB-vs-N + acc-vs-N + scaling_laws_plan.md) and pings on completion.
#
# Models per scale (committed_view is OUT of scope): rg / AU-Net2-word / Llama.
# Budget = 42 GB iso-data per the 300M Option-A plan (byte 6688 steps, llama 8800).
# Resume-safe: re-running skips finished runs (sentinel runs/_done_scaling_<tag>) and resumes a
# partially-trained run from its latest checkpoint. Log: /tmp/scaling_rg.log
#
# Launch (detached, sits on the gate):
#   nohup bash /path/to/workspace/AUNet/lingua/scripts/train_main/scaling_rg_driver.sh \
#         >> /tmp/scaling_rg.log 2>&1 &
# ============================================================================
set -u
ROOT=/path/to/workspace/AUNet
cd "$ROOT/lingua"
source .venv/bin/activate
export TMPDIR=/var/tmp TOKENIZERS_PARALLELISM=false   # /tmp is noexec; needed for torch.compile
RUNROOT="$ROOT/runs"
L=/tmp/scaling_rg.log
GATE=/tmp/eval_2x2_core.log
PORT=29560

log(){ echo "[$(date '+%F %T')] $*" | tee -a "$L"; }
gpus_busy(){ nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2000{c++} END{print c+0}'; }

# 2x2 ablation completion = all 6 B/C/D cell results.json present (the real deliverable; the 2x2
# driver writes EVAL_2X2 COMPLETE only if it survives to the end — it may crash after producing
# results, so we test the results themselves, accepting the marker as an alternative signal).
GATE_CELLS=(
  bpebyte_br_greedy_root_1.3B/evals_oldeval_5bench
  bpebyte_br_greedy_root_1.3B/evals_oldeval_mmlu_arcc
  bpebyte_br_greedy_root_1.3B_oldseg_20260624/evals_5bench
  bpebyte_br_greedy_root_1.3B_oldseg_20260624/evals_mmlu_arcc
  bpebyte_br_greedy_root_1.3B_oldseg_20260624/evals_oldeval_5bench
  bpebyte_br_greedy_root_1.3B_oldseg_20260624/evals_oldeval_mmlu_arcc
)
twoxtwo_done(){ local n=0 c; for c in "${GATE_CELLS[@]}"; do ls "$RUNROOT/$c"/results*.json >/dev/null 2>&1 && n=$((n+1)); done; [ "$n" -eq 6 ]; }

# ---------- STEP 0: gate behind the 2x2 ablation + idle GPUs ----------
log "scaling_rg driver up (pid $$) — gating behind 2x2 ablation (marker OR all 6 cell results)"
until grep -q "EVAL_2X2 COMPLETE" "$GATE" 2>/dev/null || twoxtwo_done; do sleep 120; done
log "2x2 gate cleared — waiting for all GPUs idle (<2 GB used)"
until [ "$(gpus_busy)" -eq 0 ]; do sleep 60; done
log "GPUs idle — beginning serial train+eval chain"

EC_BYTE=apps/aunet/configs/eval_cmp_300M.yaml
EC_LLAMA=apps/main/configs/eval_cmp_300M_llama.yaml

# run_one <tag> <dumpdir> <train_module> <train_config> <eval_module> <eval_config> [train_overrides]
run_one(){
    local TAG=$1 DD=$2 TMOD=$3 TCFG=$4 EMOD=$5 ECFG=$6 TOV=${7:-}
    local SENT="$RUNROOT/_done_scaling_${TAG}"
    local CACHE="/var/tmp/scal_${TAG}"
    mkdir -p "$DD"
    if [ -f "$SENT" ]; then log "SKIP $TAG (sentinel present)"; PORT=$((PORT+2)); return 0; fi

    # ---- smoke (25 steps, throwaway dump) — abort chain on a broken config ----
    log "=== SMOKE $TAG (25 steps) ==="
    TMPDIR=/var/tmp TORCHINDUCTOR_CACHE_DIR=$CACHE/i TRITON_CACHE_DIR=$CACHE/t \
        torchrun --nproc-per-node 4 --master-port $PORT -m "$TMOD" config="$TCFG" $TOV \
        steps=25 checkpoint.dump.every=1000000 eval_milestones="[]" \
        dump_dir=/var/tmp/scal_smoke_$TAG > "$DD/smoke.log" 2>&1
    if ! grep -qE "step: 2[0-4]|step: 25" "$DD/smoke.log"; then
        log "SMOKE $TAG FAILED (see $DD/smoke.log) — ABORT CHAIN"; return 1
    fi
    rm -rf /var/tmp/scal_smoke_$TAG

    # ---- full train (auto-resumes from $DD/checkpoints) ----
    log "=== TRAIN $TAG -> $TCFG ${TOV:+[$TOV]} ==="
    TMPDIR=/var/tmp TORCHINDUCTOR_CACHE_DIR=$CACHE/i TRITON_CACHE_DIR=$CACHE/t \
        torchrun --nproc-per-node 4 --master-port $PORT -m "$TMOD" config="$TCFG" $TOV \
        dump_dir="$DD" 2>&1 | tee -a "$DD/train.log"
    local RC=${PIPESTATUS[0]}
    log "TRAIN $TAG exit=$RC"
    [ "$RC" -ne 0 ] && { log "TRAIN $TAG FAILED — ABORT CHAIN"; return "$RC"; }

    # ---- deferred eval on the latest checkpoint (canonical 0-shot acc_norm 4-bench) ----
    local LATEST
    LATEST=$(ls -1 "$DD/checkpoints" 2>/dev/null | sort -n | tail -1)
    if [ -z "$LATEST" ]; then
        log "EVAL $TAG SKIP — no checkpoint under $DD/checkpoints"
    else
        log "=== EVAL $TAG @ $LATEST ==="
        TMPDIR=/var/tmp TORCHINDUCTOR_CACHE_DIR=$CACHE/i TRITON_CACHE_DIR=$CACHE/t \
            torchrun --nproc-per-node 4 --master-port $((PORT+1)) -m "$EMOD" config="$ECFG" \
            ckpt_dir="$DD/checkpoints/$LATEST" dump_dir="$DD/eval_scaling" 2>&1 | tee -a "$DD/eval.log"
        log "EVAL $TAG exit=${PIPESTATUS[0]}"
    fi
    touch "$SENT"; log "DONE $TAG"; PORT=$((PORT+2))
}

# ---------- STEP 1a: 100M iso-data (42 GB) — cheapest, run first for early signal ----------
run_one 100M_aunet "$RUNROOT/cmp_100M/aunet_100M_ot"     apps.aunet.train apps/aunet/configs/aunet_100M_word.yaml            apps.aunet.eval "$EC_BYTE"  ""           || exit 1
run_one 100M_rg    "$RUNROOT/cmp_100M/v4_root_greedy_ot" apps.aunet.train apps/aunet/configs/bpebyte_100M_v4_root_greedy.yaml apps.aunet.eval "$EC_BYTE"  "steps=6688" || exit 1
run_one 100M_llama "$RUNROOT/cmp_100M/llama_100M_ot"     apps.main.train  apps/main/configs/llama_100M_overtrain.yaml         apps.main.eval  "$EC_LLAMA" ""           || exit 1
log "STEP1A_100M_DONE"

# ---------- STEP 1b: 300M iso-data (42 GB) ----------
run_one 300M_aunet "$RUNROOT/cmp_300M/aunet_300M"     apps.aunet.train apps/aunet/configs/aunet_300M_word.yaml             apps.aunet.eval "$EC_BYTE"  "" || exit 1
run_one 300M_rg    "$RUNROOT/cmp_300M/v4_root_greedy" apps.aunet.train apps/aunet/configs/bpebyte_300M_v4_root_greedy.yaml apps.aunet.eval "$EC_BYTE"  "" || exit 1
run_one 300M_llama "$RUNROOT/cmp_300M/llama_300M"     apps.main.train  apps/main/configs/llama_300M.yaml                   apps.main.eval  "$EC_LLAMA" "" || exit 1
log "STEP1B_300M_DONE / STEP1_TRAIN_EVAL_DONE"

# ---------- STEP 2-5: param counts + figures + writeup ----------
log "=== PLOT + WRITEUP (plot_scaling_rg.py) ==="
python "$ROOT/runs/plot_scaling_rg.py" 2>&1 | tee -a "$L"
log "STEP4_PLOT_DONE"

log "SCALING_RG_COMPLETE"
