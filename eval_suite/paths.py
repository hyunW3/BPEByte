"""Shared paths for the byte-model evaluation suite.

Everything the two model families are scored against lives in the AU-Net repo
(perturbation code, lm-eval task YAMLs, dumped needle/UUID pairs, BPB windows), so
both H-Net and BLT import the *same* artifacts and are therefore compared on
byte-identical prompts. Only model loading + timing differ per family.
"""
import os

# --- AU-Net repo: the single source of truth for tasks / perturbations / pairs ---
AUNET = os.environ.get("AUNET_ROOT", "/path/to/workspace/AUNet")
LINGUA = f"{AUNET}/lingua"                       # apps.aunet.eval_{noise,typo,despace_mc}
TASKS = f"{LINGUA}/eval_tasks"                   # lm-eval YAMLs (include_path)
CUTE_TASKS = f"{TASKS}/gen_mc"                   # 14 CUTE subtasks (generate_until)
MMLU_TASKS = f"{TASKS}/mmlu_text"                # MMLU cloze group (57 subjects)
REPORTS = f"{AUNET}/reports"
SNIAH3_PAIRS = f"{REPORTS}/niah/sniah3_pairs.jsonl"   # Formatted-String Recall (UUID)
PROBE_PAIRS = f"{REPORTS}/niah/probe_pairs.jsonl"     # NoLiMa + MK-NIAH retrieval
BPB_WINDOWS = f"{REPORTS}/bpb_windows.jsonl"          # shared 3840-byte held-out windows

# --- per-family model code + interpreters (harnesses are venv-bound) ------------
HNET_REPO = os.environ.get("HNET_REPO", "/path/to/workspace/spacebyte.worktrees/h-net")
HNET_PYTHON = os.environ.get("HNET_PYTHON", "/path/to/home/miniconda3/envs/spacebyte/bin/python")
BLT_REPO = os.environ.get("BLT_REPO", "/path/to/workspace/blt")
BLT_PYTHON = os.environ.get("BLT_PYTHON", f"{BLT_REPO}/.venv/bin/python")

# --- canonical task sets (paper conventions) ------------------------------------
TASKS_5 = ["hellaswag", "arc_easy", "arc_challenge", "piqa", "winogrande"]
TASKS_6 = TASKS_5 + ["boolq"]                    # +BoolQ (fits 8192-B context)
CUTE_14 = ["cute_contains_char", "cute_contains_word", "cute_del_char", "cute_del_word",
           "cute_ins_char", "cute_ins_word", "cute_orth", "cute_sem", "cute_spell",
           "cute_spell_inverse", "cute_sub_char", "cute_sub_word", "cute_swap_char",
           "cute_swap_word"]
# acc_norm for HS/ARC/PIQA, acc for BoolQ/WinoGrande/MMLU (matches tab:bpb_scale)
METRIC = {"hellaswag": "acc_norm", "arc_easy": "acc_norm", "arc_challenge": "acc_norm",
          "piqa": "acc_norm", "winogrande": "acc", "boolq": "acc", "mmlu_text": "acc"}
