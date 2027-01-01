#!/bin/bash
# FlashAttention setting (the paper's decode-latency and batched-throughput tables): the paper decode path
# (DK=0, bucket=paper, every BD_* switch at the batch-1 setting) with the main / global attention through
# flash_attn_with_kvcache (BD_TRUNK_ATTN=flash): BPEByte / AUNet trunk, every Transformer layer.
#   launch_flash.sh <jobs.tsv> <raw dir>
#     jobs_flash_bpebyte.tsv            BPEByte, W1 + W2, all B
#     jobs_flash_transformer_aunet.tsv  Transformer, AUNet (released rule = official, 64-byte window), W1 + W2, all B
#     jobs_flash_aunet_min_tail.tsv     AUNet with the incremental (min_tail) rule, W1, B = 1 / 4 / 16 / 32
# PY must have flash_attn (we used 2.8.3 next to xformers 0.0.30, which needs XFORMERS_IGNORE_FLASH_VERSION_CHECK=1;
# xformers is used by the prefill and by the reference forward of check=1 only, not by the decode step).
S="$(cd "$(dirname "$0")" && pwd)"
JOBS=$(realpath "${1:?jobs.tsv}"); mkdir -p "${2:?raw dir}"; RAW=$(realpath "$2")
export DK=0 BD_UP=paper BD_LOCAL=bshd BD_FUSE=1 BD_TRUNK_ATTN=flash XFORMERS_IGNORE_FLASH_VERSION_CHECK=1
for g in ${GPUS:-0 1 2 3}; do
  bash "$S/worker.sh" $g "$JOBS" "$RAW" > "$RAW/worker$g.log" 2>&1 &
  sleep 15
done
wait
echo ALLDONE > "$RAW/ALLDONE"
