#!/usr/bin/env python3
"""MMLU-text with ALL metrics recorded (acc, acc_norm, acc_bytes).

axes.downstream keeps only paths.METRIC["mmlu_text"]="acc"; this dumps the full
aggregate row so acc_norm is preserved.

  HNet: $HNET_PYTHON mmlu_allmetrics.py --family hnet --model hnet_1stage_XL \
            --num_fewshot 3 --out out/revalidation/hnet_mmlu_3shot_allmetrics.json
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths                    # noqa: E402
from common import compat       # noqa: E402
from lm_eval import simple_evaluate  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=["blt", "hnet"], required=True)
    ap.add_argument("--model", default="hnet_1stage_XL")
    ap.add_argument("--num_fewshot", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--max_len", type=int, default=8192)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)

    if args.family == "blt":
        from blt_eval.harness import BLTHarness, build_blt
        ck = f"{paths.BLT_REPO}/hf-weights"
        model, tok, patcher = build_blt(f"{ck}/blt_1b", f"{ck}/entropy_model", args.max_len)
        lm, tag = BLTHarness(model, tok, patcher, args.batch_size, args.max_len), "blt-1b"
    else:
        from hnet_eval.harness import HNetHarness, build_hnet
        lm, tag = HNetHarness(build_hnet(args.model), args.batch_size, args.max_len), args.model

    res = simple_evaluate(lm, tasks=["mmlu_text"], num_fewshot=args.num_fewshot,
                          task_manager=compat.safe_task_manager(paths.MMLU_TASKS),
                          limit=args.limit, log_samples=False, bootstrap_iters=0)["results"]
    agg = {k: v for k, v in res.get("mmlu_text", {}).items() if "acc" in k}
    out = {"model": tag, "axis": "mmlu_allmetrics", "num_fewshot": args.num_fewshot,
           "limit": args.limit, "mmlu_text": agg}
    json.dump(out, open(args.out, "w"), indent=2, default=str)
    print(json.dumps(out, indent=2, default=str))
    print("WROTE", args.out)


if __name__ == "__main__":
    main()
