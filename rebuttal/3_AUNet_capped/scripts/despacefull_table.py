#!/usr/bin/env python3
"""Despace on the full item sets of HellaSwag (10,042) / ARC-Easy (2,376) / PIQA (1,838) for the 100M runs:
clean accuracy, accuracy after removing all spaces from the context and the answer options (despaceall), and the
drop, as 3-task means of acc_norm (so Clean is the Table 4 accuracy); seed mean +- sd over 777 / 778 / 779.
Gives the Clean / Despaced / Delta columns of the 100M block of tab:aunet_capped and the Despace column of
tab:parser_robust_seeds. With --robust it adds S-NIAH-3 (UUID) per run, read from robust_seeds_table.json
(../../4_parser_ablation_100M_multiseed/scripts/robust_seeds_table.py) or, for runs missing there, from
<dir>/<run>.items.jsonl of the directories given with --niah.

Input: <root>/<run>/results.json from stage `despacefull` of
../../4_parser_ablation_100M_multiseed/scripts/robustness/run_robustness.sh (despace_mc with harness.limit=100000).

  python despacefull_table.py <root> [--robust robust_seeds_table.json] [--niah <dir> ...] [--out despacefull_100m.json]
"""
import argparse, collections, json, os

import numpy as np

T3 = ("hellaswag", "arc_easy", "piqa")
ROWS = [("OnlineBPE", "rg_snapshot_repro"), ("boundary +1", "rg_off1"), ("boundary +2", "rg_off2"), ("Fixed Pattern", "stride4p57"),
        ("Llama 3 (32K)", "rg_llama3_V32k"), ("GPT-4o (200K)", "rg_o200k"), ("N-gram vocab", "rg_randtrie_mcr"), ("LZW vocab", "rg_lzw"),
        ("AUNet", "aunet_snap"), ("+ fixed cap 9 B", "aunet_bcap9"), ("+ regex cap 8 chars", "aunet_wcap8"),
        ("+ fixed cap 4 B", "aunet_bcap4"), ("+ regex cap 4 chars", "aunet_wcap4")]
run = lambda b, s: f"aunet_snap_s{s}" if b == "aunet_snap" else (b if s == 777 else f"{b}_s{s}")
ms = lambda x: f"{np.mean(x):.1f} +- {np.std(x, ddof=1):.1f}"


def stats(path):
    x = json.load(open(path))["results"]
    c = np.mean([100 * np.mean(x[f"despace_mc_{t}_clean"]["bits"]["acc_norm"]) for t in T3])
    d = np.mean([100 * np.mean(x[f"despace_mc_{t}_despaceall"]["bits"]["acc_norm"]) for t in T3])
    return float(c), float(d)


def uuid_items(path):
    d = collections.defaultdict(list)
    for l in open(path):
        z = json.loads(l)
        if z["cell"].startswith("sniah3/"):
            d[z["cell"]].append(z["exact"])
    return float(np.mean([100 * np.mean(v) for v in d.values()]))      # mean of the four length cells


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--robust")
    ap.add_argument("--niah", nargs="*", default=[])
    ap.add_argument("--out", default="despacefull_100m.json")
    a = ap.parse_args()
    rb = json.load(open(a.robust)) if a.robust else {}

    def uuid(r):
        if r in rb:
            return rb[r]["niah_tasks"]["sniah3"]
        for d in a.niah:
            if os.path.exists(f"{d}/{r}.items.jsonl"):
                return uuid_items(f"{d}/{r}.items.jsonl")
        return None

    out, base = {}, None
    print("| Parser | Clean | Despaced | Drop | Drop vs OnlineBPE (777 / 778 / 779) | UUID |\n|---|---|---|---|---|---|")
    for lab, b in ROWS:
        runs = [run(b, s) for s in (777, 778, 779)]
        if not all(os.path.exists(f"{a.root}/{r}/results.json") for r in runs):
            continue
        v = [stats(f"{a.root}/{r}/results.json") for r in runs]
        c, d = np.array([x[0] for x in v]), np.array([x[1] for x in v])
        dr = c - d
        base = dr if base is None else base
        dd = dr - base
        u = [uuid(r) for r in runs]
        out[lab] = {"runs": runs, "clean": c.tolist(), "despaced": d.tolist(), "drop": dr.tolist(), "uuid": u}
        print(f"| {lab} | {ms(c)} | {ms(d)} | {ms(dr)} | " + ("-" if b == "rg_snapshot_repro" else f"{dd.mean():+.1f} ({' / '.join(f'{x:+.1f}' for x in dd)})")
              + f" | {'-' if None in u else ms(u)} |")
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
