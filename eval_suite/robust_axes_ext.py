#!/usr/bin/env python3
"""Robustness axes for the external references (BLT-1B, H-Net) with a configurable task set.

`common/axes.py` hard-codes the paper's task sets (noise: HS+ARC-E, typo: HS only). This runner
takes `--tasks`, so the same four axes can be scored on the project's unified basis
(HellaSwag+ARC-Easy, limit 2000) or extended to ARC-Challenge / PIQA / BoolQ. Perturbations and
scoring come from the AU-Net repo, so every model sees byte-identical prompts.

  $BLT_PYTHON  robust_axes_ext.py --family blt  --axis noise --tasks hellaswag arc_easy \
      --limit 2000 --threshold 1.335442066192627 --out out.json
  $HNET_PYTHON robust_axes_ext.py --family hnet --axis despace --tasks arc_challenge piqa boolq \
      --limit 2000 --out out.json

PBP is 0 by construction for byte models (the canonical and space-committed cuts are the same
bytes); it is included only so the claim can be verified rather than assumed.
"""
import argparse
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths                          # noqa: E402

# metric per task: acc_norm where lm-eval defines it, acc otherwise
MK = {"hellaswag": "acc_norm,none", "arc_easy": "acc_norm,none", "arc_challenge": "acc_norm,none",
      "piqa": "acc_norm,none", "boolq": "acc,none", "winogrande": "acc,none"}


def build_lm(args):
    if args.family == "blt":
        from blt_eval.harness import BLTHarness, build_blt
        ck = f"{paths.BLT_REPO}/hf-weights"
        model, tok, patcher = build_blt(f"{ck}/blt_1b", f"{ck}/entropy_model", args.max_len)
        released = float(patcher.threshold)
        if args.threshold is not None:
            patcher.threshold = float(args.threshold)
        print(f"[blt] patching threshold: released={released:.6f} -> in use={float(patcher.threshold):.6f}",
              flush=True)
        return BLTHarness(model, tok, patcher, args.batch_size, args.max_len), \
            {"model": "blt-1b", "threshold": float(patcher.threshold)}
    from hnet_eval.harness import HNetHarness, build_hnet
    return HNetHarness(build_hnet(args.model), args.batch_size, args.max_len), {"model": args.model}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=["blt", "hnet"], required=True)
    ap.add_argument("--model", default="hnet_1stage_XL")
    ap.add_argument("--axis", choices=["noise", "typo", "despace", "pbp"], required=True)
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--limit", type=int, default=2000)
    ap.add_argument("--base_seed", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--max_len", type=int, default=8192)
    ap.add_argument("--threshold", type=float, default=None, help="BLT entropy patching threshold")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)

    # The despace / pbp probes read BOTH the task list and the variant set from the environment
    # at import time -- DESPACE_FULL in particular decides whether the 100%-removal endpoints
    # (despace / despaceans / despaceall) get built at all. Set every one of them before the
    # imports below; setting DESPACE_FULL inside the despace branch is too late and silently
    # yields only the graded 10/40/70 ladder.
    os.environ["DESPACE_TASKS"] = ",".join(args.tasks)
    os.environ["PBP_MC_TASKS"] = ",".join(args.tasks)
    os.environ["DESPACE_ANSWER"] = "1"
    os.environ["DESPACE_FULL"] = "1"

    # The BLT repo ships its own top-level `apps` package; importing the harness first would pin
    # sys.modules["apps"] to it and then `apps.aunet.eval_noise` disappears. Put the AU-Net repo
    # in front and pull the perturbation code in BEFORE the model is built.
    sys.path.insert(0, paths.LINGUA)
    sys.modules.pop("apps", None)
    from common import compat                     # noqa: E402  (lm-eval shims)
    from lm_eval import simple_evaluate            # noqa: E402
    from apps.aunet.eval_noise import expand_noise_tasks, summarize_noise          # noqa: E402
    from apps.aunet.eval_typo import expand_typo_tasks, summarize_typo             # noqa: E402
    from apps.aunet.eval_typo_ds import expand_typo_ds_tasks, summarize_typo_ds    # noqa: E402
    from apps.aunet.eval_despace_mc import run_despace_mc                          # noqa: E402
    from apps.aunet.eval_pbp_mc import run_pbp_mc                                  # noqa: E402

    lm, meta = build_lm(args)
    out = {"axis": args.axis, "tasks": args.tasks, "limit": args.limit,
           "batch_size": args.batch_size, "max_len": args.max_len, "base_seed": args.base_seed}
    out.update(meta)

    if args.axis in ("noise", "typo"):
        if args.axis == "noise":
            tlist = expand_noise_tasks([x for t in args.tasks for x in (t, f"{t}_noise")],
                                       base_seed=args.base_seed)
            summarize = summarize_noise
        else:
            tlist = expand_typo_tasks([x for t in args.tasks for x in (t, f"{t}_typo")],
                                      base_seed=args.base_seed)
            tlist = expand_typo_ds_tasks(tlist, base_seed=args.base_seed)

            def summarize(res):
                merged = dict(summarize_typo(res))
                merged.update(summarize_typo_ds(res))
                return merged
        res = simple_evaluate(lm, tasks=tlist, num_fewshot=0,
                              task_manager=compat.safe_task_manager(), limit=args.limit,
                              log_samples=False, bootstrap_iters=0)["results"]
        res.update(summarize(res))
        deltas = {}
        for t in args.tasks:
            mk = MK.get(t, "acc_norm,none")
            agg = res.get(f"{t}_{args.axis}_avg", {})
            clean = res.get(t, {}).get(mk)
            pert = agg.get(mk, agg.get(mk.split(",")[0]))
            if clean is None or pert is None:
                continue
            out[t] = {"clean": clean, "perturbed": pert, "delta": 100 * (pert - clean),
                      "metric": mk, "n_variants": agg.get("n_variants")}
            deltas[t] = out[t]["delta"]
        out[f"{args.axis}_delta_mean"] = st.mean(deltas.values()) if deltas else None
        out["raw"] = {k: v for k, v in res.items() if isinstance(v, dict)}
    elif args.axis == "despace":
        res = run_despace_mc(lm.loglikelihood, limit=args.limit)
        deltas = {}
        for t in args.tasks:
            c = res.get(f"despace_mc_{t}_clean", {}).get("acc")
            a = (res.get(f"despace_mc_{t}_all100") or res.get(f"despace_mc_{t}_despaceall") or {}).get("acc")
            if c is None or a is None:
                continue
            out[t] = {"clean": c, "perturbed": a, "delta": 100 * (a - c), "metric": "acc"}
            deltas[t] = out[t]["delta"]
        out["despace_delta_mean"] = st.mean(deltas.values()) if deltas else None
        out["raw"] = res
    else:  # pbp
        res = run_pbp_mc(lm.loglikelihood, limit=args.limit)
        deltas = {}
        for t in args.tasks:
            c = res.get(f"pbp_mc_{t}_canonical", {}).get("acc")
            a = res.get(f"pbp_mc_{t}_space", {}).get("acc")
            if c is None or a is None:
                continue
            out[t] = {"canonical": c, "space": a, "delta": 100 * (a - c), "metric": "acc"}
            deltas[t] = out[t]["delta"]
        out["pbp_delta_mean"] = st.mean(deltas.values()) if deltas else None
        out["raw"] = res

    json.dump(out, open(args.out, "w"), indent=2, default=str)
    print(f"=== {args.family} {args.axis} ===")
    print(json.dumps({k: v for k, v in out.items() if k != "raw"}, indent=2, default=str))
    print("WROTE", args.out)


if __name__ == "__main__":
    main()
