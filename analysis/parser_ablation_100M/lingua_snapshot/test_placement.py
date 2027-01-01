"""CPU check of the root1/root2 port: (1) rootN training mask == root mask shifted by N (tail
clamp aside), (2) training mask (online_levels_mask) == eval/generation mask (get_levels_mask) for
every placement, (3) bytes/patch through the real tokenize()."""
import itertools, json, sys
import numpy as np
sys.path.insert(0, ".")
from apps.aunet.data.regex_cutting import RegexArgs, RegexPool
from apps.aunet.data.data import tokenize

H = "/path/to/home/AUNet"
DOC = f"{H}/data/dclm_baseline_1.0_2shards_shuffled/dclm_baseline_1.0_2shards.chunk.14.jsonl"
TOK = f"{H}/tokenizer/llama3/tokenizer.model"


def args(pl):
    return RegexArgs(strategy={"bpe_br": "1@1"}, bpe_tokenizer_path=TOK, bpe_online=True,
                     bpe_online_mode="greedy", bpe_online_placement=pl, bpe_context_prefix=0)


docs = [json.loads(l) for l in itertools.islice(open(DOC), 200)]
pools = {pl: RegexPool(args(pl)) for pl in ("root", "root1", "root2")}
bad_shift = bad_gen = 0
for d in docs[:30]:
    t = d["text"]
    m = {pl: np.asarray(p.online_levels_mask(t, add_bos=0, add_eos=0)) for pl, p in pools.items()}
    n = len(m["root"])
    for N, pl in ((1, "root1"), (2, "root2")):
        exp = np.zeros(n, dtype=int)
        idx = np.nonzero(m["root"][1:])[0] + 1          # interior root boundaries (skip forced pos 0)
        exp[np.minimum(idx + N, n - 1)] = 1
        exp[0] = 1
        got = (m[pl] > 0).astype(int)
        bad_shift += int((got != exp).sum())
    for pl, p in pools.items():
        g = np.asarray(p.get_levels_mask(list(t.encode())))
        bad_gen += int(((g > 0).astype(int)[1:] != (m[pl] > 0).astype(int)[1:]).sum())
print(f"shift mismatches (30 docs): {bad_shift}; train-vs-eval mask mismatches: {bad_gen}")
for pl in ("root", "root1", "root2"):
    nb = npatch = 0
    for tn, _ in tokenize(((x, None) for x in docs), add_bos=True, add_eos=True, tokenizer_type="bytes", regex=args(pl)):
        nb += tn[1].shape[0] - 2
        npatch += int((tn[1] > 0).sum()) - 1
    print(f"{pl:6s} bytes/patch = {nb / npatch:.4f}")
txt = "The quick brown fox jumps over the lazy dog."
for pl, p in pools.items():
    mk = p.online_levels_mask(txt, add_bos=0, add_eos=0)
    b = txt.encode(); cuts, prev = [], 0
    for i, v in enumerate(mk):
        if v > 0 and i > 0:
            cuts.append(b[prev:i].decode()); prev = i
    cuts.append(b[prev:].decode())
    print(f"{pl:6s} " + "|".join(cuts))
