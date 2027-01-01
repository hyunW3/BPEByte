"""Shared helpers for the generation-framed multiple-choice tasks.

Each stock lm-eval task here is `output_type: multiple_choice` (it scores the
loglikelihood of every candidate and takes the argmax). These variants instead
PROMPT the model with lettered/natural options and have it GENERATE the answer,
which a regex filter parses and `exact_match` scores.

Selection bias: MC models (and the underlying LMs) have position/letter priors
(e.g. a tendency to pick "A", or the longest option). Several stock tasks also
place the gold answer at a FIXED index (sciq's correct answer is always last,
copa/piqa gold tracks a 0/1 label). To neutralise this we SHUFFLE the options
per doc. The shuffle is seeded deterministically from the doc's stem text, so:
  * it is reproducible across runs, and
  * it is IDENTICAL for every model (AUNet / BPEByte / Llama), keeping the
    comparison apples-to-apples.
"""

import hashlib
import random
import re

import datasets

LETTERS = ["A", "B", "C", "D", "E", "F", "G", "H"]


def _seed_from(text: str) -> int:
    # Stable 64-bit seed from the doc stem -> same shuffle every run, every model.
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)


def _shuffle(choices, gold_idx, seed_text):
    order = list(range(len(choices)))
    random.Random(_seed_from(seed_text)).shuffle(order)
    shuffled = [choices[order_i] for order_i in order]
    new_gold = order.index(gold_idx)
    return shuffled, new_gold


def make_mcq(stem, choices, gold_idx, seed_text, question=None, shuffle=True, letter_fmt="{}"):
    """Render a lettered MCQ prompt + gold label, optionally shuffling choices.

    stem       : context shown before the options (already preprocessed)
    question   : optional instruction line placed between stem and options
    letter_fmt : format for the option label from its letter; default "{}" -> "A". Pass
                 "Option {}" -> "Option A" to probe whether a multi-token label is scored better
                 than a bare letter (the discriminating last patch is the SAME letter either way).
    returns    : dict with q_text (full prompt ending in 'Answer:') and q_answer (label)
    """
    if shuffle:
        choices, gold_idx = _shuffle(choices, gold_idx, seed_text)
    labels = [letter_fmt.format(LETTERS[i]) for i in range(len(choices))]
    lines = [stem]
    if question:
        lines.append(question)
    lines += [f"{labels[i]}. {c}" for i, c in enumerate(choices)]
    lines.append("Answer:")
    return {
        "q_text": "\n".join(lines),
        "q_answer": labels[gold_idx],
        "gold": gold_idx,
        # Answer labels for the letter-LIKELIHOOD variant (output_type:multiple_choice):
        # score P(label | q_text) and argmax instead of generating it (loglikelihood path,
        # which works for BPEByte unlike its degenerate bt greedy generation).
        "letters": labels,
    }


# --------------------------------------------------------------------------- #
# hellaswag                                                                    #
# --------------------------------------------------------------------------- #
def _hs_preprocess(text):
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    text = text.replace("  ", " ")
    return text


def process_hellaswag(dataset: datasets.Dataset) -> datasets.Dataset:
    def _doc(doc):
        ctx = doc["ctx_a"] + " " + doc["ctx_b"].capitalize()
        stem = _hs_preprocess(doc["activity_label"] + ": " + ctx)
        choices = [_hs_preprocess(e) for e in doc["endings"]]
        label = doc["label"]
        gold = int(label) if str(label).strip() != "" else 0
        return make_mcq(stem, choices, gold, seed_text=stem,
                        question="Which is the most plausible continuation?")
    return dataset.map(_doc)


# --------------------------------------------------------------------------- #
# arc_easy / arc_challenge  (shared schema)                                    #
# --------------------------------------------------------------------------- #
def process_arc(dataset: datasets.Dataset) -> datasets.Dataset:
    def _doc(doc):
        choices = list(doc["choices"]["text"])
        labels = [str(l).strip() for l in doc["choices"]["label"]]
        gold = labels.index(str(doc["answerKey"]).strip())
        stem = "Question: " + doc["question"]
        return make_mcq(stem, choices, gold, seed_text=doc["question"])
    return dataset.map(_doc)


# --------------------------------------------------------------------------- #
# openbookqa                                                                   #
# --------------------------------------------------------------------------- #
def process_openbookqa(dataset: datasets.Dataset) -> datasets.Dataset:
    def _doc(doc):
        choices = list(doc["choices"]["text"])
        labels = [str(l).strip() for l in doc["choices"]["label"]]
        gold = labels.index(str(doc["answerKey"]).strip())
        stem = doc["question_stem"]
        return make_mcq(stem, choices, gold, seed_text=doc["question_stem"])
    return dataset.map(_doc)


# --------------------------------------------------------------------------- #
# piqa                                                                         #
# --------------------------------------------------------------------------- #
def process_piqa(dataset: datasets.Dataset) -> datasets.Dataset:
    def _doc(doc):
        choices = [doc["sol1"], doc["sol2"]]
        stem = "Question: " + doc["goal"]
        return make_mcq(stem, choices, int(doc["label"]), seed_text=doc["goal"],
                        question="Which solution is more appropriate?")
    return dataset.map(_doc)


def process_piqa_opt(dataset: datasets.Dataset) -> datasets.Dataset:
    """piqa with 'Option A' / 'Option B' labels instead of bare 'A' / 'B' (letter_fmt probe)."""
    def _doc(doc):
        choices = [doc["sol1"], doc["sol2"]]
        stem = "Question: " + doc["goal"]
        return make_mcq(stem, choices, int(doc["label"]), seed_text=doc["goal"],
                        question="Which solution is more appropriate?", letter_fmt="Option {}")
    return dataset.map(_doc)


_STOP = {"the", "a", "an", "to", "of", "in", "on", "at", "for", "with", "and", "or", "is",
         "are", "be", "it", "its", "your", "you", "i", "that", "this", "as", "by", "from",
         "into", "up", "out", "over", "do", "does", "can", "will", "would", "then", "so",
         "if", "but", "not", "they", "them", "their", "he", "she", "his", "her", "we", "our",
         "about", "around", "few", "each", "all", "more", "most", "some", "any", "just",
         "only", "very", "well", "also", "than", "after", "before", "when", "where", "while",
         "how", "what", "which", "there", "here", "until", "down", "off", "back", "such"}


def _norm(w):
    return "".join(c for c in w.lower() if c.isalnum())


def _keyword(prim, other):
    """Salient word unique to `prim` vs `other`: the FIRST non-stopword content word (the
    distinguishing action/object usually comes early); fall back to longest unique, then first."""
    other_norm = {_norm(w) for w in other}
    uniq = [w for w in prim if _norm(w) and _norm(w) not in other_norm]
    content = [w for w in uniq if _norm(w) not in _STOP]
    if content:
        return content[0]
    return (max(uniq, key=lambda w: len(_norm(w))) if uniq else (prim[0] if prim else ""))


def process_piqa_kw(dataset: datasets.Dataset) -> datasets.Dataset:
    """Like piqa_gen_ll_fdw, but for WEAK docs (the two solutions diverge at word 0, so the
    first-divergent-word carries no shared context) it scores a salient distinguishing KEYWORD
    instead of the arbitrary first word. Strong docs (shared prefix) keep first-divergent-word."""
    def _doc(doc):
        wa, wb = str(doc["sol1"]).split(), str(doc["sol2"]).split()
        i = 0
        while i < len(wa) and i < len(wb) and wa[i] == wb[i]:
            i += 1
        if i >= 1:  # strong: shared prefix -> first divergent word (cloze completion)
            ca = wa[i] if i < len(wa) else (wa[-1] if wa else str(doc["sol1"]))
            cb = wb[i] if i < len(wb) else (wb[-1] if wb else str(doc["sol2"]))
            q = ("Question: " + str(doc["goal"]) + "\nAnswer: " + " ".join(wa[:i])).rstrip()
        else:       # weak: no shared context -> salient distinguishing keyword
            ca, cb = _keyword(wa, wb), _keyword(wb, wa)
            q = "Question: " + str(doc["goal"]) + "\nAnswer:"
        return {"q_text": q, "fdw_choices": [ca, cb], "gold": int(doc["label"])}
    return dataset.map(_doc)


def process_piqa_fdw(dataset: datasets.Dataset) -> datasets.Dataset:
    """First-Divergent-Word likelihood: a cloze over a MEANINGFUL word, not a symbol.

    The two solutions are word-split; the longest shared word-prefix is appended to the prompt
    (it cancels in the likelihood ratio anyway), and the FIRST word where they differ becomes
    each option's score target. So the model is asked to complete the answer with the
    distinguishing content word, e.g. P('clockwise') vs P('counterclockwise'). No options are
    listed (pure cloze); gold indexes [sol1_word, sol2_word]. 0-shot.
    """
    def _doc(doc):
        wa, wb = str(doc["sol1"]).split(), str(doc["sol2"]).split()
        i = 0
        while i < len(wa) and i < len(wb) and wa[i] == wb[i]:
            i += 1
        shared = " ".join(wa[:i])
        # first divergent word per option; fall back to the last word if one is a strict prefix.
        ca = wa[i] if i < len(wa) else (wa[-1] if wa else str(doc["sol1"]))
        cb = wb[i] if i < len(wb) else (wb[-1] if wb else str(doc["sol2"]))
        q = ("Question: " + str(doc["goal"]) + "\nAnswer: " + shared).rstrip()
        return {"q_text": q, "fdw_choices": [ca, cb], "gold": int(doc["label"])}
    return dataset.map(_doc)


def _fdw_over_options(stem, options, gold, answer_label="\nAnswer: "):
    """Generic first-divergent-word for N options: strip the longest common WORD-prefix across
    all options, score each option's first divergent word (cloze). Falls back to an option's last
    word if it is a strict prefix of another. Used for hellaswag/arc (4-way) like piqa (2-way)."""
    splits = [str(o).split() for o in options]
    i = 0
    while splits and all(i < len(s) for s in splits) and len({s[i] for s in splits}) == 1:
        i += 1
    shared = " ".join(splits[0][:i]) if (i > 0 and splits) else ""
    div = [(s[i] if i < len(s) else (s[-1] if s else "")) for s in splits]
    q = (stem + answer_label + shared).rstrip()
    return {"q_text": q, "fdw_choices": div, "gold": int(gold)}


def process_hellaswag_fdw(dataset: datasets.Dataset) -> datasets.Dataset:
    def _doc(doc):
        ctx = doc["ctx_a"] + " " + doc["ctx_b"].capitalize()
        stem = _hs_preprocess(doc["activity_label"] + ": " + ctx)
        options = [_hs_preprocess(e) for e in doc["endings"]]
        label = doc["label"]
        gold = int(label) if str(label).strip() != "" else 0
        return _fdw_over_options(stem, options, gold)
    return dataset.map(_doc)


def process_arc_fdw(dataset: datasets.Dataset) -> datasets.Dataset:
    def _doc(doc):
        options = list(doc["choices"]["text"])
        labels = [str(l).strip() for l in doc["choices"]["label"]]
        gold = labels.index(str(doc["answerKey"]).strip())
        return _fdw_over_options("Question: " + doc["question"], options, gold)
    return dataset.map(_doc)


# --------------------------------------------------------------------------- #
# sciq  (gold is ALWAYS index 3 in the stock task -> shuffling is essential)   #
# --------------------------------------------------------------------------- #
def process_sciq(dataset: datasets.Dataset) -> datasets.Dataset:
    def _doc(doc):
        choices = [doc["distractor1"], doc["distractor2"], doc["distractor3"],
                   doc["correct_answer"]]
        support = doc["support"].strip()
        stem = (support + "\n" if support else "") + "Question: " + doc["question"]
        return make_mcq(stem, choices, 3, seed_text=doc["question"])
    return dataset.map(_doc)


# --------------------------------------------------------------------------- #
# copa  (cause/effect -> A/B)                                                  #
# --------------------------------------------------------------------------- #
def process_copa(dataset: datasets.Dataset) -> datasets.Dataset:
    def _doc(doc):
        ask = "What was the cause?" if doc["question"] == "cause" else "What happened as a result?"
        choices = [doc["choice1"], doc["choice2"]]
        return make_mcq(doc["premise"].strip(), choices, int(doc["label"]),
                        seed_text=doc["premise"], question=ask)
    return dataset.map(_doc)


# --------------------------------------------------------------------------- #
# winogrande  (fill the blank -> A/B)                                          #
# --------------------------------------------------------------------------- #
def process_winogrande(dataset: datasets.Dataset) -> datasets.Dataset:
    def _doc(doc):
        sentence = doc["sentence"].replace("_", "____")
        choices = [doc["option1"], doc["option2"]]
        gold = int(doc["answer"]) - 1  # answer is "1"/"2"
        return make_mcq(sentence, choices, gold, seed_text=doc["sentence"],
                        question="Which option best fills the blank?")
    return dataset.map(_doc)


# --------------------------------------------------------------------------- #
# boolq  (binary Yes/No -> generate the word; no shuffle, it's not positional) #
# --------------------------------------------------------------------------- #
def process_boolq(dataset: datasets.Dataset) -> datasets.Dataset:
    def _doc(doc):
        q_text = (f"{doc['passage']}\nQuestion: {doc['question']}?\n"
                  f"Answer (Yes or No):")
        # gold indexes doc_to_choice=["No","Yes"] for the word-likelihood variant (boolq_gen_ll).
        return {"q_text": q_text, "q_answer": "Yes" if int(doc["label"]) == 1 else "No",
                "gold": int(doc["label"])}
    return dataset.map(_doc)
