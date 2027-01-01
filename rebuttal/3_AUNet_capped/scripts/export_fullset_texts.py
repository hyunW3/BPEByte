#!/usr/bin/env python3
"""Export context + gold-answer texts of the FULL HellaSwag / ARC-Easy / PIQA item sets, clean and despaceall, with the
eval_despace_mc builder (the items and variants of the full-set Despace evaluation). Rows
{group: downstream|despace, bench, key, text}, the input format of bpp_bench.py.
Run from a lingua tree:  python export_fullset_texts.py <out.jsonl>"""
import json, sys
sys.path.insert(0, ".")
from apps.aunet.eval_despace_mc import _items_for, _build
out = sys.argv[1]; rows = []
for t in ("hellaswag", "arc_easy", "piqa"):
    items = _items_for(t, 100000)
    for i, it in enumerate(items):
        for g, v in (("downstream", "clean"), ("despace", "despaceall")):
            ctx, cont = _build(it, v, i)[it["gold"]]
            rows.append({"group": g, "bench": t, "key": i, "text": ctx + cont})
    print(t, len(items), flush=True)
with open(out, "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
