#!/usr/bin/env python3
"""Benchmark-complete robustness axes for the external references (BLT-1B, H-Net).

Unlike axes.noise/axes.typo (HS+ARC-E / HS only, base_seed=0), this runs the
noise or typo suite on ALL THREE benchmarks (hellaswag, arc_easy, arc_challenge)
with a configurable base_seed so the perturbed text can match the matched-trio
runs (which use harness.numpy_random_seed=1234).

  BLT :  $BLT_PYTHON robust_bench_axis.py --family blt --axis noise --limit 2000 \
             --base_seed 1234 --max_len 4096 --out out/revalidation/blt_noise3_s1234.json
  HNet:  $HNET_PYTHON robust_bench_axis.py --family hnet --model hnet_1stage_XL \
             --axis typo --limit 2000 --base_seed 1234 --out out/revalidation/hnet_typo3_s1234.json
"""
import argparse
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths                    # noqa: E402
sys.path.insert(0, paths.LINGUA)  # apps.aunet.eval_{noise,typo,typo_ds}
from common import compat       # noqa: E402
from lm_eval import simple_evaluate  # noqa: E402

BENCHES = ["hellaswag", "arc_easy", "arc_challenge"]
MK = "acc_norm,none"


def build_lm(args):
    if args.family == "blt":
        from blt_eval.harness import BLTHarness, build_blt
        ck = f"{paths.BLT_REPO}/hf-weights"
        model, tok, patcher = build_blt(f"{ck}/blt_1b", f"{ck}/entropy_model", args.max_len)
        return BLTHarness(model, tok, patcher, args.batch_size, args.max_len), "blt-1b"
    from hnet_eval.harness import HNetHarness, build_hnet
    return HNetHarness(build_hnet(args.model), args.batch_size, args.max_len), args.model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=["blt", "hnet"], required=True)
    ap.add_argument("--model", default="hnet_1stage_XL")
    ap.add_argument("--axis", choices=["noise", "typo"], required=True)
    ap.add_argument("--benches", nargs="+", default=BENCHES)
    ap.add_argument("--limit", type=int, default=2000)
    ap.add_argument("--base_seed", type=int, default=1234)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--max_len", type=int, default=8192)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)

    if args.axis == "noise":
        from apps.aunet.eval_noise import expand_noise_tasks, summarize_noise
        tlist = expand_noise_tasks(
            [x for b in args.benches for x in (b, f"{b}_noise")], base_seed=args.base_seed)
        summarize, avg_suffix = summarize_noise, "_noise_avg"
    else:
        from apps.aunet.eval_typo import expand_typo_tasks, summarize_typo
        from apps.aunet.eval_typo_ds import expand_typo_ds_tasks, summarize_typo_ds
        tlist = []
        if "hellaswag" in args.benches:
            tlist += expand_typo_tasks(["hellaswag", "hellaswag_typo"], base_seed=args.base_seed)
        ds = [x for b in args.benches if b != "hellaswag" for x in (b, f"{b}_typo")]
        tlist += expand_typo_ds_tasks(ds, base_seed=args.base_seed)

        def summarize(res):
            out = dict(summarize_typo(res))
            out.update(summarize_typo_ds(res))
            return out
        avg_suffix = "_typo_avg"

    res = simple_evaluate(build_lm(args)[0], tasks=tlist, num_fewshot=0,
                          task_manager=compat.safe_task_manager(), limit=args.limit,
                          log_samples=False, bootstrap_iters=0)["results"]
    res.update(summarize(res))

    per_task, deltas = {}, []
    for b in args.benches:
        c = res.get(b, {}).get(MK)
        p = res.get(f"{b}{avg_suffix}", {}).get(MK, res.get(f"{b}{avg_suffix}", {}).get("acc_norm"))
        if c is None or p is None:
            continue
        d = 100 * (p - c)
        per_task[b] = {"clean": c, args.axis: p, "delta": d}
        deltas.append(d)

    tag = "blt-1b" if args.family == "blt" else args.model
    out = {"name": tag, "axis": f"{args.axis}3", "benches": args.benches,
           "limit": args.limit, "base_seed": args.base_seed,
           "per_task": per_task, "delta_mean": st.mean(deltas) if deltas else None,
           "raw": {k: v.get(MK) for k, v in res.items() if isinstance(v, dict) and MK in v}}
    json.dump(out, open(args.out, "w"), indent=2)
    print(json.dumps({k: v for k, v in out.items() if k != "raw"}, indent=2))
    print("WROTE", args.out)


if __name__ == "__main__":
    main()
