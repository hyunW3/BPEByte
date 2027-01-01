"""Generation-framed MMLU (all 57 subjects).

Stock `mmlu` is `output_type: multiple_choice` (scores the loglikelihood of each
A-D candidate and argmaxes). This variant PROMPTS the model with lettered options
and has it GENERATE the answer letter, parsed by a regex filter and scored with
exact_match.

MMLU's `cais/mmlu` schema places the gold answer at a FIXED index per doc
(`answer` is the int 0-3 of the original option order), so we SHUFFLE the four
options per doc to neutralise position/letter priors. The shuffle is seeded
deterministically from the question text (via the shared `make_mcq`), so it is
reproducible across runs and identical for every model (AUNet / BPEByte / Llama).
"""

import os
import sys

# gen_mc_helpers.py lives in the PARENT gen_mc dir (this file is in gen_mc/mmlu_gen/).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gen_mc_helpers import make_mcq  # noqa: E402

import datasets  # noqa: E402


def process_mmlu(dataset: datasets.Dataset) -> datasets.Dataset:
    def _doc(doc):
        question = doc["question"].strip()
        choices = list(doc["choices"])
        gold_idx = int(doc["answer"])
        stem = "Question: " + question
        return make_mcq(stem, choices, gold_idx, seed_text=question)

    return dataset.map(_doc)
