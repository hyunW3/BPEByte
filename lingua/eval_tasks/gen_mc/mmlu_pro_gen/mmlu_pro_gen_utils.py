"""Generation-framed MMLU-Pro (all 14 categories).

Stock `mmlu_pro` is a chain-of-thought `generate_until` task whose prompt asks the
model to reason and finish with "the answer is (X)". This variant instead PROMPTS
the model with lettered options and has it emit the answer letter directly
(short generation), parsed by a regex filter and scored with exact_match.

MMLU-Pro's `TIGER-Lab/MMLU-Pro` schema places the gold answer at a FIXED index per
doc (`answer_index` is the int 0-based position in the original `options` order),
so we SHUFFLE the options per doc to neutralise position/letter priors. The shuffle
is seeded deterministically from the question text (via the shared `make_mcq`), so
it is reproducible across runs and identical for every model
(AUNet / BPEByte / Llama).

MMLU-Pro has up to 10 options per question (letters A-J).
"""

import os
import sys

# gen_mc_helpers.py lives in the PARENT gen_mc dir (this file is in gen_mc/mmlu_pro_gen/).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gen_mc_helpers import make_mcq  # noqa: E402

import datasets  # noqa: E402

from functools import partial  # noqa: E402


def _process(dataset: datasets.Dataset, subject: str) -> datasets.Dataset:
    dataset = dataset.filter(lambda x: x["category"] == subject)

    def _doc(doc):
        question = doc["question"].strip()
        choices = list(doc["options"])
        gold_idx = int(doc["answer_index"])
        stem = "Question: " + question
        return make_mcq(stem, choices, gold_idx, seed_text=question)

    return dataset.map(_doc)


process_biology = partial(_process, subject="biology")
process_business = partial(_process, subject="business")
process_chemistry = partial(_process, subject="chemistry")
process_computer_science = partial(_process, subject="computer science")
process_economics = partial(_process, subject="economics")
process_engineering = partial(_process, subject="engineering")
process_health = partial(_process, subject="health")
process_history = partial(_process, subject="history")
process_law = partial(_process, subject="law")
process_math = partial(_process, subject="math")
process_other = partial(_process, subject="other")
process_philosophy = partial(_process, subject="philosophy")
process_physics = partial(_process, subject="physics")
process_psychology = partial(_process, subject="psychology")
