#!/bin/bash
# Everything behind the reported numbers, in order:
#   1. min_tail exactness vs the official full re-application (CPU, 48 shards) -> results/min_tail_check_summary.json
#   2. CPU boundary cost vs prefix length (natural / despaced text)          -> results/parser_scaling_min_tail.json
#   3. GPU decode latency, normal text and despaced text (DK=0, R=5)          -> results/latency_{normal,despace}_dk0.md
# Inputs (env): LINGUA, PY, AUNET_CKPT_ROOT, AUNET_TOK, REAL_TEXT (bpb_windows.jsonl), DCLM_VAL, CODE_DIR (see README).
set -u
Q="$(cd "$(dirname "$0")" && pwd)"; W=${WORK:-$Q/work}; mkdir -p $W/check
PY=${PY:-python}; LINGUA=${LINGUA:-$Q/../../lingua}
export REAL_TEXT=${REAL_TEXT:-/path/to/workspace/AUNet/reports/bpb_windows.jsonl}
cd $LINGUA
for k in $(seq 0 47); do
  env PYTHONPATH=.:$Q/decode $PY -u $Q/checks/min_tail_check.py $k 48 $W/check/shard$k.json > $W/check/shard$k.log 2>&1 < /dev/null &
done
wait
$PY - "$W/check" <<'PY'
import json, glob, sys
O = sys.argv[1]; agg = {}; ex = []
for f in sorted(glob.glob(f"{O}/shard*.json")):
    for s, v in json.load(open(f))["sections"].items():
        a = agg.setdefault(s, [0, 0, 0]); a[0] += v["tasks"]; a[1] += v["bytes"]; a[2] += v["mismatch"]; ex += v["examples"]
json.dump({"sections": agg, "examples": ex[:20]}, open(f"{O}/summary.json", "w"), indent=1)
print(agg, "total bytes", sum(v[1] for v in agg.values()), "mismatch", sum(v[2] for v in agg.values()))
PY
$PY $Q/make_despace.py $REAL_TEXT $W/despace.jsonl
PYTHONPATH=.:$Q/decode $PY $Q/checks/despace_parser_scaling_min_tail.py $W/despace.jsonl $W/parser_scaling_min_tail.json
DK=0 R=5 OUT=$W/raw_normal_dk0 bash $Q/run_decode_latency.sh > $W/run_normal_dk0.log 2>&1
DK=0 R=5 OUT=$W/raw_despace_dk0 TEXT=$W/despace.jsonl EXTRA=prefill_mask_eager=1 bash $Q/run_decode_latency.sh > $W/run_despace_dk0.log 2>&1
$PY $Q/decode/aggregate.py $W/raw_normal_dk0;  mv $W/latency.md $W/latency_normal_dk0.md;  mv $W/latency.json $W/latency_normal_dk0.json
$PY $Q/decode/aggregate.py $W/raw_despace_dk0; mv $W/latency.md $W/latency_despace_dk0.md; mv $W/latency.json $W/latency_despace_dk0.json
echo "ALL RUNS DONE $(date)"
