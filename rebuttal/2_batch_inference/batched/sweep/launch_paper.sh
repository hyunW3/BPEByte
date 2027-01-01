#!/bin/bash
# Setting 1 (paper decode path): DK=0 and every BD_* switch at the batch-1 paper setting; byte models use
# bucket=paper (trunk on all rows with plain SDPA, no row gather). Results: ../results_paper/raw
# Setting 2 (batch-oriented kernels): DK=1 with sweep/jobs.tsv (bucket=pow2, default BD_*), see README.
S="$(cd "$(dirname "$0")" && pwd)"
RAW=${RAW:-$S/../results_paper/raw}; mkdir -p $RAW
export DK=0 BD_UP=paper BD_LOCAL=bshd BD_FUSE=1 BD_TRUNK_ATTN=row
for g in ${GPUS:-0 1 2 3}; do
  setsid nohup $S/worker.sh $g $S/jobs_paper.tsv $RAW > $RAW/../worker_gpu$g.log 2>&1 < /dev/null &
  sleep 2
done
