#!/usr/bin/env python3
"""95% CIs for the full 100M parser-ablation table (tab:parser_ablation_full), same convention as
scripts/probes/ci_main_table.py:
paired item bootstrap (B=2000, seed 0, 2.5/97.5 percentile). Within each task the items are
resampled with replacement and the same resampled indices are used for every arm, so the
difference to the OnlineBPE baseline is a paired difference.

  accuracy   HellaSwag / ARC-Easy / PIQA acc_norm, full sets, and their mean (Avg.)
  BPB        held-out DCLM, resampling unit = one scored batch (2 x 8,192 B), 75 batches

Input (<R> = --results, default ./results):
  <R>/downstream/<arm>.json   {task: {doc_id: [...], acc_norm: [...]}}  (compact, see --pack)
  <R>/heldout/<arm>.jsonl     row of rebuttal/4_parser_ablation_100M_multiseed/scripts/heldout_fmha_pairs.py (pair_ce_nats)
The per-arm lm-eval outputs with item-level logging come from
rebuttal/4_parser_ablation_100M_multiseed/scripts/eval_clean.sh (harness.log_samples=true).

  python ci_parser_ablation.py --results <R> --pack <dir with <arm>/results.json>   # lm-eval -> compact
  python ci_parser_ablation.py --results <R> [--B 2000]   -> <R>/ci.json, <R>/ci.md
"""
import argparse, json, math, os

import numpy as np

R = "results"                                   # set by --results
ARMS = [  # key, label, group
    ("rg_snapshot_repro", "OnlineBPE (Llama 3, 128K)", "parser"),
    ("rg_off1", "boundary +1 byte", "parser"),
    ("rg_off2", "boundary +2 bytes", "parser"),
    ("stride4p57", "Fixed stride", "parser"),
    ("rg_randtrie_mcr", "Random trie", "parser"),
    ("rg_lzw", "LZW dictionary", "parser"),
    ("rg_lz78", "LZ78 dictionary", "parser"),
    ("lb_aunet_100M", "AUNet (whitespace)†", "parser"),
    ("lb_rg_100M", "OnlineBPE, earlier code†", "parser"),
    ("rg_llama3_V32k", "Llama 3, cut to 32K", "vocab"),
    ("rg_gpt2", "GPT-2 (50K)", "vocab"),
    ("rg_qwen2", "Qwen2 (152K)", "vocab"),
    ("rg_o200k", "GPT-4o o200k (200K)", "vocab"),
]
REF = "rg_snapshot_repro"
REF_OF = {"lb_aunet_100M": "lb_rg_100M"}       # extra same-code comparison
TASKS = ["hellaswag", "arc_easy", "piqa"]
ALL = ["hellaswag", "arc_easy", "arc_challenge", "boolq", "piqa", "winogrande"]
METRIC = {"hellaswag": "acc_norm", "arc_easy": "acc_norm", "arc_challenge": "acc_norm", "piqa": "acc_norm",
          "boolq": "acc", "winogrande": "acc"}


def pack(src):
    os.makedirs(f"{R}/downstream", exist_ok=True)
    for key, _, _ in ARMS:
        p = f"{src}/{key}/results.json"
        if not os.path.exists(p):
            print(f"[skip] {key}")
            continue
        j = json.load(open(p))
        out = {"results": {t: j["results"][t] for t in ALL}, "samples": {}}
        for t in ALL:
            rows = sorted(j["samples"][t], key=lambda r: r["doc_id"])
            out["samples"][t] = {"doc_id": [r["doc_id"] for r in rows],
                                 **{m: [r[m] for r in rows] for m in ("acc", "acc_norm") if m in rows[0]}}
        json.dump(out, open(f"{R}/downstream/{key}.json", "w"))
        print(f"[pack] {key}")


def ci(point, boots):
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"value": float(point), "ci95": [float(lo), float(hi)], "half_width": float((hi - lo) / 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pack")
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    global R
    R = a.results
    if a.pack:
        return pack(a.pack)
    rng = np.random.default_rng(a.seed)
    arms = [k for k, _, _ in ARMS if os.path.exists(f"{R}/downstream/{k}.json")
            and os.path.exists(f"{R}/heldout/{k}.jsonl")]
    label = {k: l for k, l, _ in ARMS}

    # ---- accuracy ----
    D = {k: json.load(open(f"{R}/downstream/{k}.json"))["samples"] for k in arms}
    A = {}
    for t in TASKS:
        ids = D[arms[0]][t]["doc_id"]
        assert all(D[k][t]["doc_id"] == ids for k in arms), t
        A[t] = np.array([D[k][t][METRIC[t]] for k in arms], dtype=float) * 100        # [arm, item]
    n = {t: A[t].shape[1] for t in TASKS}
    pt = {t: A[t].mean(1) for t in TASKS}
    bt = {t: np.empty((a.B, len(arms))) for t in TASKS}
    for b in range(a.B):
        for t in TASKS:
            bt[t][b] = A[t][:, rng.integers(0, n[t], n[t])].mean(1)
    pt["avg"] = np.mean([pt[t] for t in TASKS], 0)
    bt["avg"] = np.mean([bt[t] for t in TASKS], 0)

    # ---- held-out BPB ----
    H = {k: json.loads(open(f"{R}/heldout/{k}.jsonl").read().strip().splitlines()[-1]) for k in arms}
    P = np.array([H[k]["pair_ce_nats"] for k in arms]) / math.log(2)                 # [arm, pair]
    npair = P.shape[1]
    pt["bpb"] = P.mean(1)
    bt["bpb"] = np.empty((a.B, len(arms)))
    for b in range(a.B):
        bt["bpb"][b] = P[:, rng.integers(0, npair, npair)].mean(1)

    res = {"B": a.B, "seed": a.seed, "n_items": {**n, "bpb_pairs": npair}, "arms": {}}
    for i, k in enumerate(arms):
        r = {"label": label[k], "bytes_per_patch": H[k]["bytes_per_patch"]}
        for c in ("bpb", *TASKS, "avg"):
            r[c] = ci(pt[c][i], bt[c][:, i])
            for name, ref in (("d_ref", REF), ("d_ref2", REF_OF.get(k))):
                if ref and ref in arms and ref != k:
                    j = arms.index(ref)
                    d = ci(pt[c][i] - pt[c][j], bt[c][:, i] - bt[c][:, j])
                    d["ref"] = ref
                    r[c][name] = d
        res["arms"][k] = r
    json.dump(res, open(f"{R}/ci.json", "w"), indent=1)

    def v(x, f):
        return f"{x['value']:{f}} ± {x['half_width']:{f}}"

    def d(x, f, key="d_ref"):
        if key not in x:
            return "—"
        y = x[key]
        sig = "**" if y["ci95"][0] > 0 or y["ci95"][1] < 0 else ""
        return f"{sig}{y['value']:+{f}} [{y['ci95'][0]:+{f}}, {y['ci95'][1]:+{f}}]{sig}"

    md = [f"# 100M parser ablation, 95% CI (paired item bootstrap, B={a.B}, seed {a.seed})", "",
          f"items: HS {n['hellaswag']}, ARC-E {n['arc_easy']}, PIQA {n['piqa']}; BPB {npair} batches of 2 x 8,192 B", "",
          "## Value ± half-width", "",
          "| Boundary rule | B/patch | BPB | HS | ARC-E | PIQA | Avg. |", "|---|---:|---:|---:|---:|---:|---:|"]
    for k in arms:
        r = res["arms"][k]
        md.append(f"| {r['label']} | {r['bytes_per_patch']:.2f} | {v(r['bpb'], '.3f')} | " +
                  " | ".join(v(r[t], ".1f") for t in (*TASKS, "avg")) + " |")
    md += ["", f"## Paired difference to {label[REF]} (95% CI; bold = CI excludes 0)", "",
           "| Boundary rule | ΔBPB | ΔHS | ΔARC-E | ΔPIQA | ΔAvg. |", "|---|---:|---:|---:|---:|---:|"]
    for k in arms:
        if k == REF:
            continue
        r = res["arms"][k]
        md.append(f"| {r['label']} | {d(r['bpb'], '.3f')} | " + " | ".join(d(r[t], ".1f") for t in (*TASKS, "avg")) + " |")
    for k, ref in REF_OF.items():
        if k in arms and ref in arms:
            r = res["arms"][k]
            md.append(f"| {r['label']} vs {label[ref]} | {d(r['bpb'], '.3f', 'd_ref2')} | " +
                      " | ".join(d(r[t], ".1f", "d_ref2") for t in (*TASKS, "avg")) + " |")
    open(f"{R}/ci.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
