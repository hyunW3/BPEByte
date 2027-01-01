#!/usr/bin/env python3
"""std_bench.py with the LAMBADA cloze tasks of tab:lambada_gpt3 enabled.

Runs ../std_bench.py unchanged, after registering the two task YAMLs of lingua/eval_tasks/lambada_gpt3/
(found through run_ext.TASKS_DIR = lingua/eval_tasks) as opt-in tasks, with the same headline metric as
lambada_openai (acc = greedy exact match of the answer word):
  lambada_openai_gpt3   "<passage without its last word> ____. ->" + " <word>"   (cloze format of Brown et al. 2020)
  lambada_gpt3_answer   "<passage without its last word> ____. Answer:" + " <word>"   (separator ablation)
Both equal lm-eval's lambada_openai_cloze_yaml except target_delimiter "" (see the YAML header).

  python std_bench_lambada.py --model bpebyte_1.3b --tasks lambada_openai_gpt3 --num_fewshot 5 --out X.json
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import std_bench  # noqa: E402
import run_ext  # noqa: E402  (put on sys.path by std_bench)

CLOZE = ["lambada_openai_gpt3", "lambada_gpt3_answer"]
std_bench.EXTRA_TASKS += [t for t in CLOZE if t not in std_bench.EXTRA_TASKS]
run_ext.METRIC.update({t: "acc" for t in CLOZE})

if __name__ == "__main__":
    std_bench.main()
