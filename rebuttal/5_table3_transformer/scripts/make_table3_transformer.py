#!/usr/bin/env python3
"""The S-NIAH needle-value table (tab:niah_aunet) with a Transformer row, under both distance definitions.

  submitted : (1 - depth) x context length, i.e. needle -> end of the haystack (summary.json "bins")
  revised   : answer start - needle value start, in bytes of the scored text (summary.json "tbins"); the paper
              table shows its "<512" and ">=512" columns

Source: $AUNET_ROOT/reports/niah/needle_variants/summary.json, written by
scripts/niah/needle_variants/needle_variants_summary.py and needle_variants_true_dist.py (paper scoring, the same
items for all three models; llama = the matched 1B Transformer). All = mean of the four context-length cells.
Writes table3_<definition>.md and table3_transformer.csv into the parent directory of this script.

  AUNET_ROOT=<data root> python scripts/make_table3_transformer.py
"""
import csv, json, os
from pathlib import Path

L = Path(os.environ.get("AUNET_ROOT", "/path/to/workspace/AUNet"))
OUT = Path(__file__).resolve().parent.parent
S = json.load(open(L / "reports/niah/needle_variants/summary.json"))
VALUES = [("num7", "7-digit number (S-NIAH-2)"), ("uuid", "UUID (S-NIAH-3)"), ("digits32", "32 random digits"),
          ("letters32", "32 random letters"), ("tok4", "BPE-token groups (7x4)"), ("rand4", "Random-letter groups (7x4)")]
MODELS = [("llama", "Transformer"), ("aunet", "AUNet"), ("bpebyte", "BPEByte")]
DEFS = {"submitted": ("bins", ("<256", "256-512", ">=512")), "revised": ("tbins", ("<256", "256-512", "<512", ">=512"))}

csv_rows = []
for d, (key, cols) in DEFS.items():
    md = ["| Needle value | Model | B/patch | >=4B (%) | " + " | ".join(cols) + " | All |", "|---|---|---:|---:|" + "---:|" * (len(cols) + 1)]
    for t, tname in VALUES:
        for j, (m, mname) in enumerate(MODELS):
            s = S[f"{t}|{m}"]; b = s[key]
            acc = [100 * b[c][0] for c in cols]; al = 100 * sum(s["len"].values()) / 4
            bpp = "-" if m == "llama" else f"{s['bpp']:.1f}"       # the Transformer has no byte parser
            ge4 = "-" if m == "llama" else f"{100 * s['ge4']:.1f}"
            md.append(f"| {tname if j == 0 else ''} | {mname} | {bpp} | {ge4} | " + " | ".join(f"{x:.1f}" for x in acc) + f" | {al:.1f} |")
            row = dict(distance_def=d, needle_value=t, model=mname, b_per_patch=bpp, ge4_pct=ge4)
            for c, x in zip(cols, acc):
                row[f"acc_{c}"] = round(x, 1); row[f"n_{c}"] = b[c][1]
            row["acc_all"] = round(al, 1)
            csv_rows.append(row)
    (OUT / f"table3_{d}.md").write_text("\n".join(md) + "\n")
    print(f"wrote table3_{d}.md")
fields = []
for r in csv_rows:
    fields += [k for k in r if k not in fields]
with open(OUT / "table3_transformer.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields, restval=""); w.writeheader(); w.writerows(csv_rows)
