#!/usr/bin/env python3
"""Unified BLT evaluation entry point. One axis per invocation; JSON to --out.

  $PY blt/run.py --ckpt_dir hf-weights/blt_1b --entropy_ckpt_dir hf-weights/entropy_model \
       --axis downstream --num_fewshot 0 --out out/ds0.json
  axes: downstream | noise | typo | despace | formatted_string | retrieval | cute | bpb
        | throughput | params

Run with the BLT interpreter (paths.BLT_PYTHON). See blt/suite.sh for the full run.
"""
import argparse, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # eval_suite root
import paths                                # noqa: E402
from common import axes                     # noqa: E402
from blt_eval import bench                        # noqa: E402
from blt_eval.harness import BLTHarness, build_blt  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", required=True)
    ap.add_argument("--entropy_ckpt_dir", required=True)
    ap.add_argument("--axis", required=True)
    ap.add_argument("--tasks", nargs="+", default=paths.TASKS_6)
    ap.add_argument("--num_fewshot", type=int, default=0)
    ap.add_argument("--limit", type=float, default=None)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=8192)
    ap.add_argument("--include_path", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)

    model, tok, patcher = build_blt(args.ckpt_dir, args.entropy_ckpt_dir, args.max_len)
    if args.axis == "params":
        res = bench.params(model)
    elif args.axis == "throughput":
        res = bench.throughput(model, tok, patcher, bsz=args.batch_size,
                               seqlen=min(args.max_len, 4096))
    else:
        lm = BLTHarness(model, tok, patcher, args.batch_size, args.max_len)
        res = _run_lm_axis(lm, args)

    res = {"model": "blt-1b", "axis": args.axis, **res}
    json.dump(res, open(args.out, "w"), indent=2, default=str)
    print(json.dumps({k: v for k, v in res.items() if k != "raw"}, indent=2, default=str))
    print("WROTE", args.out)


def _run_lm_axis(lm, args):
    a = args.axis
    if a == "downstream":
        ip = args.include_path or (paths.MMLU_TASKS if "mmlu_text" in args.tasks else None)
        return axes.downstream(lm, args.tasks, args.num_fewshot, args.limit, ip)
    if a == "noise":
        return axes.noise(lm, int(args.limit) if args.limit else 500)
    if a == "typo":
        return axes.typo(lm, int(args.limit) if args.limit else 500)
    if a == "despace":
        return axes.despace(lm, int(args.limit) if args.limit else 500)
    if a == "formatted_string":
        return axes.formatted_string(lm)
    if a == "retrieval":
        return axes.retrieval(lm)
    if a == "cute":
        return axes.cute(lm, int(args.limit) if args.limit else None)
    if a == "bpb":
        return axes.bpb(lm)
    raise SystemExit(f"unknown axis {a!r}")


if __name__ == "__main__":
    main()
