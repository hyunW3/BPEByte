#!/usr/bin/env bash
# Score Chinese S-NIAH on one model's final checkpoint.
#   GPU=0 RUN=bpebyte_zh_300M bash run_sniah_zh.sh            # -> $ZH_RUNS/$RUN/sniah_zh/<step>/results.json
#   GPU=0 RUN=transformer_zh_300M bash run_sniah_zh.sh        # Transformer (apps.main.eval)
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
out="$D/$RUN/sniah_zh/$STEP"
[ -s "$out/results.json" ] && { echo "skip $RUN/$STEP (done)"; exit 0; }
render_task "$out" || exit 1
cd "$LINGUA" || exit 1
echo "START $RUN/$STEP ($FAMILY) -> $out"
CUDA_VISIBLE_DEVICES=$GPU torchrun --nproc-per-node 1 --master-port $((29700 + GPU)) -m $ENTRY \
  config="$Z/eval_sniah_zh.yaml" harness.include_path="$out/tasks" ckpt_dir="$CKPT" dump_dir="$out" $EXTRA > "$out/log" 2>&1
rc=$?
[ -s "$out/results.json" ] || { echo "FAILED $RUN/$STEP rc=$rc: no results.json (see $out/log)" >&2; exit 1; }
echo "DONE $RUN/$STEP rc=$rc"
