"""Generation-framed process_docs for the extra MC tasks (race, social_iqa, commonsense_qa).

These mirror the stock lm-eval tasks but reframe them as `generate_until`: the model is
PROMPTED with lettered options and GENERATES the answer letter, which a regex filter parses
and `exact_match` scores. Options are SHUFFLED per doc (seeded deterministically from a stable
doc field) to neutralise the letter/position selection bias shared by base LMs.

The shuffle + prompt rendering live in the shared `gen_mc_helpers.make_mcq`, reused here so the
mitigation is byte-for-byte identical across families (arc/piqa/... and race/social_iqa/csqa)
and across models (AUNet / BPEByte / Llama).
"""

import ast
import os
import sys

import datasets

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_mc_helpers import make_mcq, LETTERS  # noqa: E402,F401


# --------------------------------------------------------------------------- #
# race  (EleutherAI/race, name="high")                                        #
#   `problems` is an ast-encoded list of dicts; the LAST one is the question   #
#   to answer. Each problem: {question, options[4], answer in "A".."D"}.       #
# --------------------------------------------------------------------------- #
def process_race(dataset: datasets.Dataset) -> datasets.Dataset:
    letter_to_num = {"A": 0, "B": 1, "C": 2, "D": 3}

    def _doc(doc):
        problems = ast.literal_eval(doc["problems"])
        problem = problems[-1]
        choices = [problem["options"][i] for i in range(4)]
        gold = letter_to_num[str(problem["answer"]).strip()]
        stem = ("Article: " + doc["article"].strip() + "\n\n"
                + "Question: " + problem["question"].strip())
        return make_mcq(stem, choices, gold, seed_text=doc["article"])

    return dataset.map(_doc)


# --------------------------------------------------------------------------- #
# social_iqa  (allenai/social_i_qa)                                           #
#   context + question + answerA/answerB/answerC; label is "1"/"2"/"3".        #
# --------------------------------------------------------------------------- #
def process_social_iqa(dataset: datasets.Dataset) -> datasets.Dataset:
    def _doc(doc):
        choices = [doc["answerA"], doc["answerB"], doc["answerC"]]
        gold = int(str(doc["label"]).strip()) - 1
        stem = (doc["context"].strip() + "\n"
                + "Question: " + doc["question"].strip())
        return make_mcq(stem, choices, gold, seed_text=doc["context"] + doc["question"])

    return dataset.map(_doc)


# --------------------------------------------------------------------------- #
# commonsense_qa  (tau/commonsense_qa)                                        #
#   question + choices.text/choices.label; answerKey letter -> gold via label. #
# --------------------------------------------------------------------------- #
def process_commonsense_qa(dataset: datasets.Dataset) -> datasets.Dataset:
    def _doc(doc):
        choices = list(doc["choices"]["text"])
        labels = [str(l).strip() for l in doc["choices"]["label"]]
        gold = labels.index(str(doc["answerKey"]).strip())
        stem = "Question: " + doc["question"].strip()
        return make_mcq(stem, choices, gold, seed_text=doc["question"])

    return dataset.map(_doc)
