#!/bin/bash
# Latency CI: R independent repetitions (fresh process per model per rep) of the paper's latency protocol
# (tab:throughput_1b), paper modes only, on one idle GPU, reps interleaved over models.
set -u
D="$(cd "$(dirname "$0")" && pwd)"
CI_OUT="${CI_OUT:-$PWD/latency_ci}"
R="${R:-5}"
for r in $(seq 1 "$R"); do
  echo "===== rep $r / $R  $(date)"
  OUT_DIR="$CI_OUT/rep$r" bash "$D/run_all.sh"
done
echo "ALL DONE $(date)"; echo "aggregate: python $D/aggregate.py $CI_OUT"
