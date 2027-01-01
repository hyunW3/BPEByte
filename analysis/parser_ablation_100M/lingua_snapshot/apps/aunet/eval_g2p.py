"""Grapheme-to-Phoneme (G2P) — the REAL PhonologyBench benchmark (Suvarna et al. 2024).

Uses the actual PhonologyBench G2P data from github.com/asuvarna31/llm_phonology (3,126 American-English
words from SIGMORPHON-2021, gold = space-separated IPA), copied to lingua/eval_tasks/phonology_g2p/.
This is BLT Table 3's "Phonology-G2P" benchmark. Generation; gold is the `phoneme` field
(space-separated IPA); scored by whitespace-normalized, CASE-SENSITIVE exact_match (IPA is case-
sensitive). num_fewshot=5 to mirror BLT's Table 3 setup. Sentinel "phonology_g2p" -> one task.

Generation is short (~20 IPA tokens) so byte models decode it like CUTE.
"""
import copy, os

# Resolve the PhonologyBench data relative to this file (repo_root/eval_tasks/phonology_g2p) so it
# works on any host/checkout; override with env G2P_DATA_DIR if the data lives elsewhere.
# apps/aunet/eval_g2p.py -> ../../eval_tasks/phonology_g2p
_DATA = os.environ.get("G2P_DATA_DIR") or os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "eval_tasks", "phonology_g2p")
)


def _norm(s: str) -> str:
    # collapse whitespace, strip; do NOT change case (IPA is case-sensitive)
    return " ".join(str(s).split())


def _process_results(doc, results):
    pred = results[0] if results else ""
    return {"exact_match": 1.0 if _norm(pred) == _norm(doc.get("phoneme", "")) else 0.0}


def _process_docs(dataset):
    # some gold phonemes carry a trailing newline -> clean so few-shot demos render on one line
    return dataset.map(lambda d: {"phoneme": _norm(d.get("phoneme", ""))})


def build_g2p_task():
    from lm_eval.api.task import ConfigurableTask
    cfg = {
        "task": "phonology_g2p",
        "dataset_path": "json",
        "dataset_kwargs": {"data_files": {"test": [f"{_DATA}/g2p_high_frequency.json", f"{_DATA}/g2p_low_frequency.json"]}},
        "output_type": "generate_until",
        "test_split": "test",
        "fewshot_split": "test",
        "num_fewshot": 5,
        "process_docs": _process_docs,
        "doc_to_text": "Grapheme: {{grapheme}}\nPhoneme:",
        "doc_to_target": " {{phoneme}}",
        "target_delimiter": "",
        "generation_kwargs": {"until": ["\n"], "max_gen_toks": 48, "do_sample": False},
        "metric_list": [{"metric": "exact_match", "aggregation": "mean", "higher_is_better": True}],
        "metadata": {"version": 1.0},
    }
    return ConfigurableTask(config=cfg | {"process_results": _process_results})


def expand_g2p_tasks(tasks):
    """Replace the 'phonology_g2p' sentinel with the built ConfigurableTask. No-op otherwise."""
    if not tasks or "phonology_g2p" not in tasks:
        return tasks
    return [build_g2p_task() if t == "phonology_g2p" else t for t in tasks]
