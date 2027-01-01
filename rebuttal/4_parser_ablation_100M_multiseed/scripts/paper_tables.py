#!/usr/bin/env python3
"""Rows of the two multi-seed 100M tables of the paper (mean +- sd over seeds 777 / 778 / 779) from the result files:

  tab:parser_ablation_100m   B/patch, BPB, 0-shot Acc (HellaSwag / ARC-Easy / PIQA mean), S-NIAH
      <- results/table4_seeds.json (table4_seeds.py), results/robust_seeds_table.json (robust_seeds_table.py)
  tab:parser_robust_seeds    PBP, Noise, Typo (4-task mean |Delta|), Despace (drop on the full HellaSwag / ARC-Easy /
                             PIQA sets), S-NIAH, S-NIAH-3
      <- results/robust_seeds_table.json, ../3_AUNet_capped/results/despacefull_100m.json (despacefull_table.py)

  python paper_tables.py [--t4 table4_seeds.json] [--robust robust_seeds_table.json] [--despacefull despacefull_100m.json]
"""
import argparse, json, os, statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
ARMS = [("rg_snapshot_repro", "OnlineBPE"), ("rg_off1", "boundary +1"), ("rg_off2", "boundary +2"), ("stride4p57", "Fixed Pattern"),
        ("rg_llama3_V32k", "Llama 3 (32K)"), ("rg_o200k", "GPT-4o (200K)"), ("rg_randtrie_mcr", "N-gram vocab"), ("rg_lzw", "LZW vocab"),
        ("aunet_snap", "AUNet")]
runs = lambda a: [f"{a}_s777", f"{a}_s778", f"{a}_s779"] if a == "aunet_snap" else [a, f"{a}_s778", f"{a}_s779"]
ms = lambda x, f=".1f": f"{st.mean(x):{f}} +- {st.stdev(x):{f}}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t4", default=f"{HERE}/../results/table4_seeds.json")
    ap.add_argument("--robust", default=f"{HERE}/../results/robust_seeds_table.json")
    ap.add_argument("--despacefull", default=f"{HERE}/../../3_AUNet_capped/results/despacefull_100m.json")
    a = ap.parse_args()
    T, R, D = json.load(open(a.t4)), json.load(open(a.robust)), json.load(open(a.despacefull))
    print("tab:parser_ablation_100m\n| | B/patch | BPB | 0-shot Acc | S-NIAH |\n|---|---|---|---|---|")
    for arm, lab in ARMS:
        t = T[arm]
        print(f"| {lab} | {t['bpp']['mean']:.2f} | {ms(t['bpb']['seeds'], '.4f')} | {ms(t['avg']['seeds'])} | {ms([R[r]['niah'] for r in runs(arm)])} |")
    print("\ntab:parser_robust_seeds\n| | PBP | Noise | Typo | Despace (full sets) | S-NIAH | S-NIAH-3 |\n|---|---|---|---|---|---|---|")
    for arm, lab in ARMS:
        v = [R[r] for r in runs(arm)]
        print(f"| {lab} | {st.mean(x['pbp'] for x in v):.2f} | {ms([x['noise'] for x in v])} | {ms([x['typo'] for x in v])} | "
              f"{ms(D[lab]['drop'])} | {ms([x['niah'] for x in v])} | {ms([x['niah_tasks']['sniah3'] for x in v])} |")


if __name__ == "__main__":
    main()
