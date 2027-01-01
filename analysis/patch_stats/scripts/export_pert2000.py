"""Noise/Typo texts for patch statistics with the SAME item limit as Clean (2,000 per task, every variant),
instead of export_texts.py's --pert_limit 400. Same text construction as export_texts.py (ctx + gold
continuation from the robustness samples). Also writes the 320 DCLM windows for the gate.
  python export_pert2000.py   -> reports/patch_stats_pert2000/texts.jsonl"""
import json, sys
sys.path.insert(0, "/path/to/workspace/AUNet/scripts/probes/patch_stats")
from export_texts import ROB_TASKS, gold_text, robustness_samples

L = "/path/to/workspace/AUNet"
OUT = f"{L}/reports/patch_stats_pert2000/texts.jsonl"
LIMIT = 2000
rows = [("dclm", "dclm", str(w["idx"]), w["text"]) for w in map(json.loads, open(f"{L}/reports/bpb_windows.jsonl"))]
S = robustness_samples()
for axis in ("noise", "typo"):
    for k in sorted(S):
        if not any(k.startswith(f"{t}_{axis}_") for t in ROB_TASKS) or k.endswith("_avg"):
            continue
        t = next(t for t in ROB_TASKS if k.startswith(f"{t}_{axis}_"))
        for s in sorted(S[k], key=lambda s: int(s["doc_id"]))[:LIMIT]:
            rows.append((axis, t, f"{k}/{s['doc_id']}", gold_text(s)))
with open(OUT, "w") as f:
    for g, b, k, x in rows:
        f.write(json.dumps({"group": g, "bench": b, "key": k, "text": x}, ensure_ascii=False) + "\n")
from collections import Counter
print(Counter((g, b) for g, b, _, _ in rows), len(rows), "->", OUT)
