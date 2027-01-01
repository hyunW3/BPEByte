"""Extra texts for the per-condition table: DCLM (gate), PBP + aligned clean twin, Chinese windows."""
import json, os, sys
L = "/path/to/workspace/AUNet"
OUT = f"{L}/reports/patch_stats_conditions/texts.jsonl"
os.makedirs(os.path.dirname(OUT), exist_ok=True)
sys.path.insert(0, f"{L}/lingua")
from apps.aunet.eval_robust_aligned import _build, _items_for
rows = []
for w in map(json.loads, open(f"{L}/reports/bpb_windows.jsonl")):
    rows.append(("dclm", "dclm", str(w["idx"]), w["text"]))
for w in map(json.loads, open(f"{L}/reports/bpb_windows_zh.jsonl")):
    rows.append(("zh", "zh_wiki", str(w["idx"]), w["text"]))
for t in ("hellaswag", "arc_easy", "arc_challenge", "piqa", "boolq"):
    items = _items_for(t, 2000)
    for ii, it in enumerate(items):
        for v, g in (("clean", "clean_aligned"), ("pbp_space", "pbp")):
            ctx, cont = _build(it, v, ii)[it["gold"]]
            rows.append((g, t, str(ii), ctx + cont))
    print(t, len(items), flush=True)
with open(OUT, "w") as f:
    for g, b, k, x in rows:
        f.write(json.dumps({"group": g, "bench": b, "key": k, "text": x}, ensure_ascii=False) + "\n")
print(len(rows), "->", OUT)
