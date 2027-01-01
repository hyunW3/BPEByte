"""Run directories of the Chinese 300M models compared in the paper (fineweb2-zh, 50 GB, GPT-2 Medium trunk).

Every script in this folder reads this list. A run directory is expected to contain
  curve_ckpts/<step>/              the final checkpoint (consolidated, with params.json)
  nosp_full/<step>/results.json    lm-eval output with per-item samples for the downstream and robustness tasks
  sniah_zh/<step>/results.json     written by sniah_zh/run_sniah_zh.sh
  sniah_zh_probe/<step>/*.jsonl    written by sniah_zh/run_probe.sh
Set ZH_RUNS to the directory that holds the run directories. To score further models, append rows.
"""
import os

RUNS = os.environ.get("ZH_RUNS", "/path/to/workspace/zh_runs")

# (label, run directory, family, period in bytes of a fixed boundary pattern or None)
MODELS = [
    ("Transformer", "transformer_zh_300M", "transformer", None),
    ("BPEByte", "bpebyte_zh_300M", "byte", None),
    ("AUNet (Fixed Pattern)", "aunet_fixed_pattern_zh_300M", "byte", 17),   # 3,4,3,4,3 bytes, repeated
    ("AUNet (space)", "aunet_space_zh_300M", "byte", None),
]
REFERENCE = "BPEByte"   # pairwise tests compare this model with every other one
