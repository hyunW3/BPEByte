"""Generation-framed multilingual MMLU (Okapi / alexandrainst/m_mmlu).

Stock `m_mmlu_<lang>` is `output_type: multiple_choice` (scores the loglikelihood
of each A-D candidate and argmaxes). This variant PROMPTS the model with lettered
options and has it GENERATE the answer letter, parsed by a regex filter and scored
with exact_match.

The `alexandrainst/m_mmlu` schema places the gold answer at a FIXED letter per doc
(`answer` is the original-order letter A-D; `option_a..option_d` are the choices in
that fixed order), so we SHUFFLE the four options per doc to neutralise
position/letter priors. The shuffle is seeded deterministically from the question
(instruction) text (via the shared `make_mcq`), so it is reproducible across runs
and identical for every model (AUNet / BPEByte / Llama).
"""

import os
import sys

# gen_mc_helpers.py lives in the PARENT gen_mc dir (this file is in gen_mc/m_mmlu_gen/).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gen_mc_helpers import make_mcq  # noqa: E402

import datasets  # noqa: E402

_LETTER_TO_IDX = {"A": 0, "B": 1, "C": 2, "D": 3}


def process_m_mmlu(dataset: datasets.Dataset) -> datasets.Dataset:
    def _doc(doc):
        question = doc["instruction"].strip()
        choices = [doc["option_a"], doc["option_b"], doc["option_c"], doc["option_d"]]
        gold_idx = _LETTER_TO_IDX[str(doc["answer"]).strip().upper()]
        return make_mcq(question, choices, gold_idx, seed_text=question)

    return dataset.map(_doc)
