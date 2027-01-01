"""Leet texts for the per-condition patch table: exactly the strings the main-table Leet column scores
(format_mc: NL-Augmenter leet_letters on the question block, seed 0, max_leet 0.5; context + " " + gold option),
on the frozen 5-task x 2,000 items of reports/format_robustness/items. -> reports/patch_stats_conditions/leet/texts.jsonl
  python export_leet.py [--fmt_dir <dir with format_mc.py>] [--items_dir <frozen items>]"""
import argparse, json, sys
from pathlib import Path
W = "/path/to/workspace/AUNet"
ap = argparse.ArgumentParser()
ap.add_argument("--fmt_dir", default=f"{W}/scripts/probes/format_mc")
ap.add_argument("--items_dir", default=f"{W}/reports/format_robustness/items")
a = ap.parse_args()
sys.path.insert(0, a.fmt_dir)
import format_mc as F
OUT = Path("/path/to/workspace/AUNet/reports/patch_stats_conditions/leet/texts.jsonl")
fs = F.formatspread_formats()
rows, changed = [], 0
for t in ("hellaswag", "arc_easy", "arc_challenge", "piqa", "boolq"):
    items = F.load_items(t, 2000, a.items_dir)
    for ii, it in enumerate(items):
        base = it["context"].rstrip(" ")
        ctx = F.perturb(t, base, "nla_leet", ii, fs)
        changed += ctx != base
        opt = it["choices"][it["gold"]]
        rows.append({"group": "leet", "bench": t, "key": str(ii), "text": ctx + " " + (opt[1:] if opt.startswith(" ") else opt)})
    print(t, len(items), flush=True)
with open(OUT, "w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(len(rows), "rows,", changed, "changed ->", OUT)
print(rows[3]["text"][:300])
