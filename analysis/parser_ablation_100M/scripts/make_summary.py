#!/usr/bin/env python3
"""Build results/summary.{json,md} and results/parser_ablation_100M_auto.tex from the raw results in results/.
Run from the report root:  python scripts/make_summary.py"""
import json, math, os

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARMS = [  # key, label, group, code
    ("rg_snapshot_repro", "OnlineBPE (Llama-3 128K)", "parser", "09-30"),
    ("lb_rg_100M", "OnlineBPE (Llama-3 128K), orig.", "parser", "07-09"),
    ("stride4p57", "Fixed stride, matched CR", "parser", "09-30"),
    ("rg_randtrie_mcr", "Random trie, matched CR", "parser", "09-30"),
    ("lb_aunet_100M", "AU-Net (word)", "parser", "07-09"),
    ("rg_off1", "OnlineBPE, boundary +1 byte", "parser", "09-30"),
    ("rg_off2", "OnlineBPE, boundary +2 bytes", "parser", "09-30"),
    ("rg_llama3_V32k", "Llama-3 vocab cut to 32K", "vocab", "09-30"),
    ("rg_gpt2", "GPT-2 (50K)", "vocab", "09-30"),
    ("rg_qwen2", "Qwen3 (152K; = Qwen2 vocab)", "vocab", "09-30"),
    ("rg_o200k", "GPT-4o o200k (200K)", "vocab", "09-30"),
]
TASKS = ["hellaswag", "arc_easy", "arc_challenge", "boolq", "piqa", "winogrande"]
MAIN = ["hellaswag", "arc_easy", "piqa"]

train = json.load(open(f"{R}/results/train/train_bpb.json"))
held = {}
for l in open(f"{R}/results/heldout/heldout_fmha.jsonl"):
    r = json.loads(l)
    held[r["tag"]] = r                                    # last row per tag wins

rows = []
for key, label, group, code in ARMS:
    if not (os.path.exists(f"{R}/results/downstream/{key}.json") and key in held and key in train):
        print(f"[skip] {key}: results not available yet")
        continue
    res = json.load(open(f"{R}/results/downstream/{key}.json"))["results"]
    ds = {}
    for t in TASKS:
        r = res[t]
        m = "acc_norm" if "acc_norm,none" in r else "acc"
        ds[t] = {"metric": m, "acc": r[f"{m},none"] * 100, "stderr": r[f"{m}_stderr,none"] * 100}
    main_avg = sum(ds[t]["acc"] for t in MAIN) / len(MAIN)
    main_se = math.sqrt(sum(ds[t]["stderr"] ** 2 for t in MAIN)) / len(MAIN)
    rows.append({"key": key, "label": label, "group": group, "code": code,
                 "train_bpb": train[key]["train_bpb_last20"],
                 "heldout_bpb": held[key]["bpb"], "bytes_per_patch": held[key]["bytes_per_patch"],
                 "downstream": ds, "main3_avg": main_avg, "main3_se": main_se,
                 "all6_avg": sum(ds[t]["acc"] for t in TASKS) / len(TASKS)})
json.dump(rows, open(f"{R}/results/summary.json", "w"), indent=1)

ref = {r["key"]: r for r in rows}["rg_snapshot_repro"]
md = ["| group | arm | code | B/patch | train BPB | held-out BPB | Δ held-out | HS | ARC-E | PIQA | HS/AE/PI | ARC-C | BoolQ | Wino |",
      "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
for r in rows:
    d = r["downstream"]
    md.append(f"| {r['group']} | {r['label']} | {r['code']} | {r['bytes_per_patch']:.2f} | {r['train_bpb']:.4f} | "
              f"{r['heldout_bpb']:.4f} | {r['heldout_bpb'] - ref['heldout_bpb']:+.4f} | "
              f"{d['hellaswag']['acc']:.1f} | {d['arc_easy']['acc']:.1f} | {d['piqa']['acc']:.1f} | "
              f"{r['main3_avg']:.2f} ± {r['main3_se']:.2f} | {d['arc_challenge']['acc']:.1f} | "
              f"{d['boolq']['acc']:.1f} | {d['winogrande']['acc']:.1f} |")
open(f"{R}/results/summary.md", "w").write("\n".join(md) + "\n")
print("\n".join(md))

# paper table: parser group + vocab group, held-out BPB and the 3-task mean
tex = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
       r"\begin{tabular}{lcccccc}", r"\toprule",
       r"Boundary rule & B/patch & Held-out BPB$\downarrow$ & HS & ARC-E & PIQA & Avg.$\uparrow$ \\", r"\midrule"]
for grp, title in [("parser", r"\multicolumn{7}{l}{\emph{Parser (matched compression)}} \\"),
                   ("vocab", r"\midrule" + "\n" + r"\multicolumn{7}{l}{\emph{Patch vocabulary (OnlineBPE)}} \\")]:
    tex.append(title)
    for r in rows:
        if r["group"] != grp or r["key"] == "lb_rg_100M":
            continue
        d = r["downstream"]
        tex.append(f"{r['label']} & {r['bytes_per_patch']:.2f} & {r['heldout_bpb']:.3f} & "
                   f"{d['hellaswag']['acc']:.1f} & {d['arc_easy']['acc']:.1f} & {d['piqa']['acc']:.1f} & "
                   f"{r['main3_avg']:.1f} \\\\")
tex += [r"\bottomrule", r"\end{tabular}",
        r"\caption{100M parser ablation (98.6M params, 21\,GB DCLM). Held-out BPB on 320 held-out DCLM windows "
        r"(1.23\,MB); downstream is 0-shot on full sets (acc\_norm). Avg.\ = mean of HS/ARC-E/PIQA "
        r"(s.e.\ $\approx$0.5). Matched-CR arms share OnlineBPE's 4.6 bytes/patch; AU-Net is not CR-matched. "
        r"The vocabulary rows compare against the OnlineBPE (Llama-3 128K) row.}",
        r"\label{tab:parser_ablation_100m}", r"\end{table}"]
open(f"{R}/results/parser_ablation_100M_auto.tex", "w").write("\n".join(tex) + "\n")
