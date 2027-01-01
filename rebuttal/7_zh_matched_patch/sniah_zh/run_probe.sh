#!/usr/bin/env bash
# Teacher-forced failure-position probe (diagnostic; not a number reported in the paper).
#   GPU=0 RUN=bpebyte_zh_300M bash run_probe.sh                                               # S-NIAH items + controls
#   GPU=0 RUN=bpebyte_zh_300M PROBE_ITEMS=items_copy.jsonl PROBE_OUT=copy.jsonl bash run_probe.sh   # copy probe
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
out="$D/$RUN/sniah_zh_probe/$STEP"; PO="${PROBE_OUT:-probe.jsonl}"
[ -s "$out/$PO" ] && { echo "skip $RUN $PO (done)"; exit 0; }
render_task "$out" || exit 1
PF=byte; [ "$FAMILY" = transformer ] && PF=llama
cd "$LINGUA" || exit 1
echo "START $RUN $PO ($FAMILY) -> $out"
SNIAH_ITEMS="$ITEMS" PROBE_OUT=$PO PROBE_FAMILY=$PF CUDA_VISIBLE_DEVICES=$GPU torchrun --nproc-per-node 1 \
  --master-port $((29650 + GPU)) "$Z/probe_sniah_zh.py" config="$Z/eval_sniah_zh.yaml" harness.include_path="$out/tasks" \
  ckpt_dir="$CKPT" dump_dir="$out" $EXTRA > "$out/log_${PO%.jsonl}" 2>&1
rc=$?
[ -s "$out/$PO" ] || { echo "FAILED $RUN $PO rc=$rc (see $out/log_${PO%.jsonl})" >&2; exit 1; }
echo "DONE $RUN $PO rc=$rc"
