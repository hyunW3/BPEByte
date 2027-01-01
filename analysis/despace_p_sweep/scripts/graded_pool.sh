#!/bin/bash
# Job pool on gpu-node GPUs 2-5 (0,1 = other tenant). One worker per GPU; a worker takes the next job
# only when its GPU has no compute process. jobs.txt lines: family|name|args...
set -uo pipefail
cd ~/aunet_ext
J=$PWD/graded_jobs.txt; LOCK=$PWD/graded_jobs.lock; O=$PWD/out/graded; mkdir -p $O/logs
say(){ echo "$(date '+%F %T') $*" | tee -a $O/pool.log; }
busy(){ local u; u=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v g=$1 '$1==g{print $2}'); nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$u"; }
pop(){ ( flock 9; l=$(head -1 $J); [ -n "$l" ] && sed -i 1d $J; echo "$l" ) 9>$LOCK; }
worker(){ local g=$1
  while true; do
    while busy $g; do sleep 60; done
    l=$(pop); [ -z "$l" ] && break
    IFS='|' read -r fam name args <<< "$l"
    case $fam in
      blt_official) out=$O/$name.json; env_cmd="env PYTHONPATH=$PWD/blt_official EVAL_SUITE=$PWD/eval_suite MASTER_ADDR=127.0.0.1 MASTER_PORT=$((29900+g)) BLT_SUPPRESS_ATTN_ERROR=1 $PWD/blt_venv/bin/python";;
      hnet) out=$O/$name.json; env_cmd="env EVAL_SUITE=$PWD/eval_suite HNET_REPO=$PWD/hnet_repo $PWD/hnet_env/bin/python";;
    esac
    [ -f $out ] && { say "skip $fam/$name"; continue; }
    say "start $fam/$name GPU$g"
    CUDA_VISIBLE_DEVICES=$g AUNET_LINGUA=$PWD/lingua SNIAH_PAIRS=$PWD/sniah123_n250_le4096_pairs.jsonl HF_DATASETS_TRUST_REMOTE_CODE=1 \
      $env_cmd run_ext_graded.py --family $fam --out $out $args > $O/logs/${fam}_$name.log 2>&1
    say "end $fam/$name exit=$? $([ -f $out ] && echo ok || echo FAIL)"
  done; say "worker GPU$g done"; }
for g in 6 7; do worker $g & done; wait; say ALL_DONE
