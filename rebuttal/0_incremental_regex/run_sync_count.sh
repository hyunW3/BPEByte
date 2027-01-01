#!/bin/bash
# Host-sync count per decode step, teacher-forced vs free-running (bench arg sync_profile=1): CUDA sync-debug
# mode switched on only inside step(), cross-checked with torch.profiler. Not a latency measurement.
#   LINGUA=<repo>/lingua PY=<python> AUNET_CKPT_ROOT=... GPU=0 DK=0 bash run_sync_count.sh <out dir>
set -u
Q="$(cd "$(dirname "$0")" && pwd)"; S=$Q/decode; P=${1:-$Q/sync}; mkdir -p $P
PY=${PY:-python}; LINGUA=${LINGUA:-$Q/../../lingua}; GPU=${GPU:-0}; DK=${DK:-0}
export AUNET_CKPT_ROOT=${AUNET_CKPT_ROOT:-/path/to/workspace/AUNet/main/main/1.3B} \
       REAL_TEXT=${REAL_TEXT:-/path/to/workspace/AUNet/reports/bpb_windows.jsonl} \
       AUNET_TOK=${AUNET_TOK:-/path/to/workspace/AUNet/tokenizer/llama3/tokenizer.model}
export TOKENIZER_PATH=$AUNET_TOK
COMMON="prompt_bytes=3839 stride=8192 n_prompts=1 weights=ckpt free=0 sync_profile=1"
for cfg in "bpebyte|family=bpebyte steps=256 modes=compile+tc+ring" \
           "aunet-window|family=aunet aunet_boundary=window steps=256 modes=compile+tc+ring" \
           "aunet-official|family=aunet aunet_boundary=official steps=256 modes=compile+tc+ring" \
           "aunet-min_tail|family=aunet aunet_boundary=min_tail steps=256 modes=compile+tc+ring" \
           "llama|family=llama steps=57 modes=compile"; do
  tag=${cfg%%|*}; args=${cfg#*|}
  (cd $LINGUA && DK=$DK OUT=$P/$tag.json CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=. \
     $PY $S/dk_run.py $S/bench_fast_decode.py $args $COMMON) > $P/$tag.log 2>&1
  echo "$tag exit $?"; grep "^\[sync\]" $P/$tag.log
done
