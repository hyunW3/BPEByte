#!/usr/bin/env python3
"""Check that `dump_items.py` reproduces the paper S-NIAH items (prompt + value, item order).
  python verify_items.py items.jsonl
Reference = $AUNET_ROOT/reports/niah/sniah123_n250_le4096_pairs.jsonl (0.5k-2k) + sniah123_n250_fit4k_pairs.jsonl (4k),
the pair files written by scripts/niah/dump_sniah_pairs.py and dump_sniah_fit_pairs.py."""
import json, os, sys
R = os.environ.get("AUNET_ROOT", "/path/to/workspace/AUNet")
ref = [json.loads(l) for l in open(f"{R}/reports/niah/sniah123_n250_le4096_pairs.jsonl")]
ref = [r for r in ref if not r["cell"].endswith("/4096")]
ref += [json.loads(l) for l in open(f"{R}/reports/niah/sniah123_n250_fit4k_pairs.jsonl")]
key = lambda c: (c.split("/")[0], int(c.split("/")[1]))
ref = sorted(ref, key=lambda r: key(r["cell"]))          # stable: keeps dump order within a cell
new = sorted((json.loads(l) for l in open(sys.argv[1])), key=lambda r: key(r["cond"]))
assert len(ref) == len(new), (len(ref), len(new))
bad = [(a["cell"], i) for i, (a, b) in enumerate(zip(ref, new))
       if a["cell"] != b["cond"] or a["prompt"] != b["prompt"] or a["values"] != [b["value"]]]
print(f"{len(new)} items, {len(bad)} mismatches", bad[:5])
sys.exit(1 if bad else 0)
