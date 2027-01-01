"""HellaSwag / ARC-Easy across all 3 framings at a given bt-generation commit_margin.

Variants:
  * likelihood        : stock hellaswag / arc_easy  (acc_norm; offline path, margin-independent)
  * letter-likelihood : hellaswag_gen_ll / arc_easy_gen_ll  (acc; offline path, margin-independent)
  * generation        : hellaswag_gen / arc_easy_gen  (exact_match; bt path -> commit_margin matters)

Set the streaming commit margin via env BT_COMMIT_MARGIN (default 2). Single GPU (gloo init).
Run:  CUDA_VISIBLE_DEVICES=N BT_COMMIT_MARGIN=1 torchrun --nproc-per-node 1 \
        -m apps.aunet.commit_margin_experiment <ckpt> <limit> <include_path>
"""
import os
import sys
import json
import traceback
import torch

from lm_eval import simple_evaluate
from lm_eval.tasks import TaskManager
from apps.aunet.eval import EvalHarnessLM
from apps.aunet.generate import (
    PackedHierarchicalCausalTransformerGenerator,
    PackedHierarchicalCausalTransformerGeneratorArgs,
    load_consolidated_model_and_tokenizer,
)
from apps.aunet.hierarchical import HierarchicalTransformer, HierarchicalArgs

TASKS = ["hellaswag", "arc_easy", "hellaswag_gen_ll", "arc_easy_gen_ll", "hellaswag_gen", "arc_easy_gen"]
if os.environ.get("CM_TASKS"):  # comma-separated override, e.g. CM_TASKS=hellaswag_gen,arc_easy_gen
    TASKS = [t.strip() for t in os.environ["CM_TASKS"].split(",") if t.strip()]


def main():
    ckpt = sys.argv[1]
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    include_path = sys.argv[3] if len(sys.argv) > 3 else None
    if not torch.distributed.is_initialized():
        os.environ.setdefault("RANK", "0"); os.environ.setdefault("WORLD_SIZE", "1")
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1"); os.environ.setdefault("MASTER_PORT", "29600")
        if torch.cuda.is_available():
            torch.cuda.set_device(0)
        torch.distributed.init_process_group(backend="gloo")

    model, tokenizer, regex_pool, _ = load_consolidated_model_and_tokenizer(
        ckpt, model_cls=HierarchicalTransformer, model_args_cls=HierarchicalArgs)
    model.eval()
    gen = PackedHierarchicalCausalTransformerGenerator(
        PackedHierarchicalCausalTransformerGeneratorArgs(max_tokens=16384, dtype="bf16"),
        model, tokenizer, regex_pool)
    wrap = EvalHarnessLM(gen)
    tm = TaskManager(include_path=include_path) if include_path else None

    margin = os.environ.get("BT_COMMIT_MARGIN", "2(default)")
    # One simple_evaluate per task, saved incrementally. The two *_gen tasks run the bt path, which
    # can hit a CUDA device-side assert on gpu-node/torch-2.8 that POISONS the context (uncatchable) --
    # so margin-independent likelihood/letter-likelihood tasks run FIRST and their results are
    # flushed to disk + stdout before generation can crash the process. Nothing completed is lost.
    out_path = os.environ.get("CM_OUT", f"cm_margin_{margin}.json")
    collected = {}
    print(f"\n=== COMMIT_MARGIN={margin}  (limit {limit}) ===", flush=True)
    for t in TASKS:
        try:
            res = simple_evaluate(model=wrap, tasks=[t], limit=limit, task_manager=tm, log_samples=True)
        except Exception as e:  # non-device errors; device asserts kill the process outright
            print(f"  {t:18} FAILED: {type(e).__name__}: {e}", flush=True)
            traceback.print_exc()
            continue
        m = (res or {}).get("results", {}).get(t, {})
        cells = [f"{k.split(',')[0]}={v:.4f}" for k, v in m.items()
                 if k.startswith(("acc_norm,", "acc,", "exact_match,")) and isinstance(v, (int, float))]
        print(f"  {t:18} " + "  ".join(cells), flush=True)
        collected[t] = {k: v for k, v in m.items() if isinstance(v, (int, float))}
        if t.endswith("_gen"):  # peek at a few bt generations
            gens = []
            for ex in (res.get("samples", {}).get(t, []) or [])[:5]:
                r = ex.get("resps", [[""]])[0]; r = r[0] if isinstance(r, list) else r
                gens.append(repr(r))
            print(f"    [{t} gens m={margin}] " + " ".join(gens), flush=True)
            collected[t]["_gens"] = gens
        with open(out_path, "w") as f:  # flush after every task so a later crash loses nothing
            json.dump({"margin": margin, "limit": limit, "results": collected}, f, indent=2)
    print(f"\n[saved -> {out_path}]", flush=True)


if __name__ == "__main__":
    main()
