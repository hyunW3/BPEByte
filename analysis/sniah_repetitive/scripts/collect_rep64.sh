#!/bin/bash
# Gather per-item S-NIAH-rep scores: trio from gpu-node out/, BLT (both thresholds) and H-Net from gpu-node S64/.
R=/path/to/workspace/AUNet/reports/niah/rep64; mkdir -p $R/scored
for f in llama aunet bpebyte; do [ -f $R/out/$f.jsonl ] && cp $R/out/$f.jsonl $R/scored/; done
scp -q gpu-node:aunet_ext/rep_probes/S64/out_hnet/hnet.jsonl $R/scored/hnet.jsonl 2>/dev/null
scp -q gpu-node:aunet_ext/rep_probes/S64/out_blt/blt.jsonl $R/scored/blt.jsonl 2>/dev/null
scp -q gpu-node:aunet_ext/rep_probes/S64/out_blt161/blt.jsonl $R/scored/blt161.jsonl 2>/dev/null
wc -l $R/scored/*.jsonl
