# H-Net batch-size check: first 500 LAMBADA items at batch 1 vs the batch-8 run in results/hnet_1stage_XL.
# Run like run_std_bench.sh's hnet case (H-Net python env, EVAL_SUITE, HNET_REPO, AUNET_ROOT, HF offline), e.g.
#   CUDA_VISIBLE_DEVICES=2 HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 AUNET_ROOT=/path/to/workspace/AUNet \
#   EVAL_SUITE=/path/to/workspace/eval_suite HNET_REPO=/path/to/workspace/hnet \
#   /path/to/home/miniconda3/envs/spacebyte/bin/python scripts/check_hnet_batch.py
# std_bench.py imports run_ext from <models.REPO>/scripts/probes/ext_ci, i.e. the AUNet checkout that has
# the std_bench code (AUNet main since merge 21565bb); STD_BENCH points at its std_bench directory.
import json, os, sys

STD_BENCH = os.environ.get("STD_BENCH", "/path/to/workspace/AUNet/scripts/probes/std_bench")
sys.path.insert(0, STD_BENCH)
import models
models.MODELS["hnet_1stage_XL"]["batch_size"] = 1
import std_bench

T = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "hnet_1stage_XL")
sys.argv = ["x", "--model", "hnet_1stage_XL", "--tasks", "lambada_openai", "--limit", "500",
            "--out", f"{T}/check_bs1_limit500.json"]
std_bench.main()
a = json.load(open(f"{T}/check_bs1_limit500.json"))["bits"]["lambada_openai"]
b = json.load(open(f"{T}/ds0_seed1234_lambada.json"))["bits"]["lambada_openai"][:500]
print("bs1", sum(a) / 5, "bs8", sum(b) / 5, "flips", sum(x != y for x, y in zip(a, b)))
