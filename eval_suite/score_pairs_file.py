#!/usr/bin/env python3
"""Score an arbitrary dumped pairs file (sniah3_pairs.jsonl format) with an external
harness (BLT-1B or H-Net), per-cell exact-match via common.axes._score_cells.

  BLT :  $BLT_PYTHON score_pairs_file.py --family blt --pairs .../sniah12_pairs.jsonl --out o.json
  HNet:  $HNET_PYTHON score_pairs_file.py --family hnet --model hnet_1stage_XL --pairs ... --out o.json
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths                    # noqa: E402
from common import axes         # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=["blt", "hnet"], required=True)
    ap.add_argument("--model", default="hnet_1stage_XL")
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--max_len", type=int, default=8192)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.family == "blt":
        from blt_eval.harness import BLTHarness, build_blt
        ck = f"{paths.BLT_REPO}/hf-weights"
        model, tok, patcher = build_blt(f"{ck}/blt_1b", f"{ck}/entropy_model", args.max_len)
        lm = BLTHarness(model, tok, patcher, args.batch_size, args.max_len)
        tag = "blt_1b"
    else:
        from hnet_eval.harness import HNetHarness, build_hnet
        lm = HNetHarness(build_hnet(args.model), args.batch_size, args.max_len)
        tag = args.model

    cells = axes._score_cells(lm, args.pairs)
    import statistics as st
    tasks = sorted({c.split("/")[0] for c in cells})
    means = {t: st.mean(v for c, v in cells.items() if c.startswith(t + "/")) for t in tasks}
    res = {"model": tag, "pairs": args.pairs, "cells": cells, "means": means}
    json.dump(res, open(args.out, "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
