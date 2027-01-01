"""Standalone launcher for the ALIGNED robustness grid (eval_robust_aligned).

Bypasses the lm-eval simple_evaluate path entirely: loads a consolidated checkpoint
through the family's own harness (apps.aunet.eval / apps.main.eval), then scores the
aligned grid via wrap.loglikelihood. Works against any vintage of the two eval.py
files (only EvalHarnessLM + the generate module are touched).

Usage (single GPU):
    CUDA_VISIBLE_DEVICES=0 torchrun --nproc-per-node 1 --master-port 29711 \
        -m apps.aunet.run_robust_aligned -- \
        --family aunet --ckpt_dir .../checkpoints/0000180000/consolidated \
        --out .../robust_aligned.json --limit 1000

`--family aunet` = byte models (AU-Net / BPEByte); `--family main` = Llama.
Re-running with the same --out resumes (completed (task, chunk) cells are skipped).
"""
import argparse
import logging
import sys

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=["aunet", "main"], required=True)
    ap.add_argument("--ckpt_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--tasks", default=None, help="comma-separated subset of the 5 tasks")
    ap.add_argument("--chunks", default=None, help="comma-separated subset of base,noise,typo")
    ap.add_argument("--max_tokens", type=int, default=16384)
    args = ap.parse_args()

    import torch
    from lingua.distributed import DistributedArgs, setup_torch_distributed
    if not torch.distributed.is_initialized():
        setup_torch_distributed(DistributedArgs())

    if args.family == "aunet":
        from apps.aunet.eval import EvalHarnessLM
        from apps.aunet.generate import (
            PackedHierarchicalCausalTransformerGenerator,
            PackedHierarchicalCausalTransformerGeneratorArgs,
            load_consolidated_model_and_tokenizer,
        )
        from apps.aunet.hierarchical import HierarchicalTransformer, HierarchicalArgs
        model, tokenizer, regex_pool, train_cfg = load_consolidated_model_and_tokenizer(
            args.ckpt_dir, model_cls=HierarchicalTransformer, model_args_cls=HierarchicalArgs)
        model.eval()
        gargs = PackedHierarchicalCausalTransformerGeneratorArgs(
            temperature=0.0, max_gen_len=1, max_tokens=args.max_tokens,
            dtype="bf16", device="cuda")
        generator = PackedHierarchicalCausalTransformerGenerator(gargs, model, tokenizer, regex_pool)
    else:
        from apps.main.eval import EvalHarnessLM
        from apps.main.generate import (
            PackedCausalTransformerGenerator,
            PackedCausalTransformerGeneratorArgs,
            load_consolidated_model_and_tokenizer,
        )
        from apps.main.transformer import LMTransformer, LMTransformerArgs
        model, tokenizer, train_cfg = load_consolidated_model_and_tokenizer(
            args.ckpt_dir, model_cls=LMTransformer, model_args_cls=LMTransformerArgs)
        model.eval()
        gargs = PackedCausalTransformerGeneratorArgs(
            temperature=0.0, max_gen_len=1, max_tokens=args.max_tokens,
            dtype="bf16", device="cuda")
        generator = PackedCausalTransformerGenerator(gargs, model, tokenizer)

    wrap = EvalHarnessLM(generator)
    logger.info(f"model loaded from {args.ckpt_dir}; scoring aligned grid -> {args.out}")

    from apps.aunet.eval_robust_aligned import run_robust_aligned
    tasks = args.tasks.split(",") if args.tasks else None
    chunks = args.chunks.split(",") if args.chunks else None
    res = run_robust_aligned(wrap.loglikelihood, limit=args.limit, tasks=tasks,
                             out_path=args.out, chunks=chunks)
    macro = res.get("macro_avg", {})
    for k in ("clean", "pbp_space", "despace", "noise_avg", "typo_avg"):
        if k in macro:
            logger.info(f"MACRO {k}: {macro[k]}")


if __name__ == "__main__":
    main()
