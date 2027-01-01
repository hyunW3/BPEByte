#!/bin/bash
# Decode latency, paper protocol (Table "Prefill / Decode", App. D.5): BPEByte, AUNet (min_tail boundary),
# AUNet (official boundary) and the Transformer decoded at the same time on a 4-GPU node, one model per GPU;
# the model->GPU assignment rotates by one GPU every repetition (each model visits every GPU). Each repetition
# starts only when ALL four GPUs have been idle for two checks 60 s apart; foreign GPU processes seen during a
# repetition are logged to $OUT/cotenant.log.
# Protocol: batch 1, BOS + 3839 B prompt, teacher-forced 256 steps x 3 prompts + 1 warm-up
# (Transformer: the 57 tokens covering the same bytes); byte models compile+tc+ring, Transformer compile.
#   LINGUA=<repo>/lingua PY=<python> AUNET_CKPT_ROOT=<1B ckpt root> DK=0 R=5 OUT=<raw dir> bash run_decode_latency.sh
#   TEXT=<despace.jsonl> EXTRA=prefill_mask_eager=1 ...   (despaced input, see make_despace.py)
# Then: python decode/aggregate.py $OUT
set -u
Q="$(cd "$(dirname "$0")" && pwd)"; S=$Q/decode; OUT=${OUT:-$Q/raw}; mkdir -p $OUT
R=${R:-5}; DK=${DK:-0}; PY=${PY:-python}; LINGUA=${LINGUA:-$Q/../../lingua}
export AUNET_CKPT_ROOT=${AUNET_CKPT_ROOT:-/path/to/workspace/AUNet/main/main/1.3B} \
       REAL_TEXT=${TEXT:-/path/to/workspace/AUNet/reports/bpb_windows.jsonl} \
       AUNET_TOK=${AUNET_TOK:-/path/to/workspace/AUNet/tokenizer/llama3/tokenizer.model}
export TOKENIZER_PATH=$AUNET_TOK
COMMON="prompt_bytes=3839 stride=8192 n_prompts=3 weights=ckpt free=0 ${EXTRA:-}"
FAMS=(bpebyte aunet-min_tail aunet-official llama)
declare -A ARG=([bpebyte]="family=bpebyte steps=256 modes=compile+tc+ring" \
                [aunet-min_tail]="family=aunet aunet_boundary=min_tail steps=256 modes=compile+tc+ring" \
                [aunet-official]="family=aunet aunet_boundary=official steps=256 modes=compile+tc+ring" \
                [llama]="family=llama steps=57 modes=compile")
desc(){ local c; for c in $(pgrep -P $1); do echo -n "$c "; desc $c; done; }
all_idle(){ [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; }
wait_all_idle(){ local n=0; while [ $n -lt 2 ]; do if all_idle; then n=$((n+1)); else n=0; fi; [ $n -lt 2 ] && sleep 60; done; }
echo "start $(date)"; nvidia-smi --query-gpu=index,name,power.limit --format=csv,noheader
for r in $(seq 1 $R); do
  done_all=1; for f in "${FAMS[@]}"; do [ -f $OUT/${f}_tf_dk${DK}_rep$r.json ] || done_all=0; done; [ $done_all = 1 ] && continue
  echo "rep$r: waiting for all GPUs idle $(date +%F\ %T)"; wait_all_idle
  pids=()
  for i in "${!FAMS[@]}"; do
    f=${FAMS[$i]}; g=$(( (i + r - 1) % 4 )); tag=${f}_tf_dk${DK}_rep$r
    (cd $LINGUA && exec env DK=$DK OUT=$OUT/$tag.json CUDA_VISIBLE_DEVICES=$g PYTHONPATH=. \
       $PY $S/dk_run.py $S/bench_fast_decode.py ${ARG[$f]} $COMMON) > $OUT/$tag.log 2>&1 &
    pids+=($!); echo "$tag gpu=$g" >> $OUT/gpu_map.txt
  done
  echo "rep$r: started $(date +%F\ %T) pids ${pids[*]}"
  while :; do
    alive=0; ds=" "; for p in "${pids[@]}"; do kill -0 $p 2>/dev/null && alive=1; ds+="$p $(desc $p) "; done
    [ $alive = 0 ] && break
    while IFS=', ' read -r p u; do
      [ -z "$p" ] && continue
      [[ "$ds" == *" $p "* ]] || echo "rep$r: foreign GPU pid $p ($u) at $(date)" >> $OUT/cotenant.log
    done < <(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader); sleep 15
  done
  for i in "${!FAMS[@]}"; do
    wait ${pids[$i]}; e=$?; tag=${FAMS[$i]}_tf_dk${DK}_rep$r
    echo "  $tag exit $e $(grep -h 'ms/byte' $OUT/$tag.log | tail -1)"
  done
done
echo ALLDONE $(date)
