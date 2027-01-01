"""CPU verification for the 100M ablation code changes (Change 1: committed_patch_idx 3rd data
view; Change 2: root placement). The fmha forward can't run on CPU, so this exercises the
data-path methods + the up() repeat_idx math in isolation. Run:
  python -m apps.aunet.verify_ablation_changes
"""
import numpy as np
import torch

from apps.aunet.data.regex_cutting import RegexArgs, RegexPool
from apps.aunet.data.byte_trie import ByteTrieIncrementalParser

TOK = "/path/to/workspace/AUNet/tokenizer/llama3/tokenizer.model"

DOCS = [
    "The quick brown fox jumps over the lazy dog.",
    "Hello, world! This is a test of online tokenization with backtracking.",
    "aaaa bbbb cccc    repeated   whitespace\n\nand newlines 12345 6789.",
    "短いテキスト with mixed 日本語 and ascii — punctuation!!! ...",
    "x",
    "ab",
]

results = []
def check(name, cond, extra=""):
    results.append((name, bool(cond)))
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {extra}")


def make_pool(mode="bt", placement="before_root", committed_view=False):
    args = RegexArgs(
        strategy={"bpe_br": "1@1"},
        bpe_tokenizer_path=TOK,
        bpe_online=True,
        bpe_online_mode=mode,
        bpe_context_prefix=0,
        bpe_online_placement=placement,
        bpe_online_committed_view=committed_view,
    )
    return RegexPool(args)


# ---------------------------------------------------------------- #
# 1. committed_view length parity (vstack would assert otherwise)   #
# ---------------------------------------------------------------- #
pool = make_pool(committed_view=True)
for d in DOCS:
    n = len(d.encode())
    lm = pool.online_levels_mask(d, add_bos=1, add_eos=1)
    cv = pool.online_committed_patch_idx(d, add_bos=1, add_eos=1)
    check(f"len parity (add_bos+eos) doc[{n}B]", len(lm) == len(cv) == n + 2,
          f"lm={len(lm)} cv={len(cv)} expect={n+2}")

# ---------------------------------------------------------------- #
# 2. committed index == streaming parser committed_levels cumcount #
#    (commit_margin parity: data side must equal what decode sees) #
# ---------------------------------------------------------------- #
for d in DOCS[:4]:
    bs = list(d.encode())
    raw = pool.committed_patch_idx(bs, mode="bt", commit_margin=2)
    # independently drive a fresh parser and count committed boundaries per byte
    p = ByteTrieIncrementalParser(pool.byte_trie, mode="bt", commit_margin=2,
                                  placement="before_root")
    ref = []
    for b in bs:
        p.feed(b)
        ref.append(sum(1 for v in p.committed_levels() if v > 0))
    check(f"committed cumcount parity doc[{len(bs)}B]", raw == ref)
    # NOTE: the RAW committed count is legitimately NON-monotone (bt transiently over-commits a
    # boundary a later byte moves right; decode rolls it back). The SETTLED index used for
    # training (online_committed_patch_idx) is the monotone/causal one — verified in section 5.

# ---------------------------------------------------------------- #
# 3. root placement: streaming finalize() == batch mask (root)     #
#    train/gen placement parity for BOTH before_root and root      #
# ---------------------------------------------------------------- #
for placement in ("before_root", "root"):
    for mode in ("bt", "greedy"):
        pl = make_pool(mode=mode, placement=placement)
        for d in DOCS:
            bs = list(d.encode())
            if not bs:
                continue
            batch_mask = pl._online_levels_mask_bytes(bs)
            parser = ByteTrieIncrementalParser(pl.byte_trie, mode=mode, placement=placement)
            for b in bs:
                parser.feed(b)
            fin = parser.finalize()[: len(bs)]
            # finalize() may be shorter if window trimmed; align lengths
            same = batch_mask == [int(v > 0) for v in fin]
            check(f"finalize==batch  {placement}/{mode} doc[{len(bs)}B]", same,
                  "" if same else f"\n   batch={batch_mask}\n   final={[int(v>0) for v in fin]}")

# ---------------------------------------------------------------- #
# 4. root vs before_root actually differ (boundary shifted by 1)   #
# ---------------------------------------------------------------- #
pl_br = make_pool(placement="before_root")
pl_rt = make_pool(placement="root")
d = DOCS[0]
bs = list(d.encode())
m_br = pl_br._online_levels_mask_bytes(bs)
m_rt = pl_rt._online_levels_mask_bytes(bs)
check("root != before_root (placement active)", m_br != m_rt,
      f"\n   br ones @ {[i for i,v in enumerate(m_br) if v]}\n   rt ones @ {[i for i,v in enumerate(m_rt) if v]}")
# same NUMBER of boundaries (just shifted), modulo last-byte clamp collisions
check("root boundary count ~ before_root", abs(sum(m_br) - sum(m_rt)) <= 1)

# ---------------------------------------------------------------- #
# 5. up() teacher-forced repeat_idx: committed path is causal and   #
#    delayed vs the cumsum path (replicates hierarchical.up math)   #
# ---------------------------------------------------------------- #
def repeat_idx_cumsum(mask):
    r = mask.cumsum(1)
    return r - r[:, 0:1].clone()

def repeat_idx_committed(committed, mask):
    r = committed.clone()
    r = r - r[:, 0:1].clone()
    n_patches = mask.cumsum(1)[:, -1:].clamp(min=1)
    return r.clamp(min=0).minimum(n_patches - 1)

pool = make_pool(committed_view=True)
for d in DOCS[:4]:
    lm = pool.online_levels_mask(d, add_bos=1, add_eos=1)
    cv = pool.online_committed_patch_idx(d, add_bos=1, add_eos=1)
    mask = torch.tensor(lm, dtype=torch.long).unsqueeze(0)
    mask[:, 0] = 1  # BOS boundary (force_first in get_pool_mask)
    committed = torch.tensor(cv, dtype=torch.long).unsqueeze(0)
    ri_c = repeat_idx_cumsum(mask)
    ri_k = repeat_idx_committed(committed, mask)
    n_patches = int(mask.cumsum(1)[0, -1])
    check(f"committed repeat_idx in-range doc[{len(lm)}]",
          int(ri_k.min()) >= 0 and int(ri_k.max()) <= n_patches - 1,
          f"min={int(ri_k.min())} max={int(ri_k.max())} n_patches={n_patches}")
    check(f"committed <= cumsum (delayed) doc[{len(lm)}]", bool((ri_k <= ri_c).all()))
    # causal: repeat_idx[t] must point at a patch whose boundary <= t (monotone, non-decreasing)
    check(f"committed repeat_idx monotone doc[{len(lm)}]",
          bool((ri_k[0, 1:] >= ri_k[0, :-1]).all()))

# ---------------------------------------------------------------- #
# 6. default (no committed_view) -> 2-row data unchanged (arity)   #
# ---------------------------------------------------------------- #
pool2 = make_pool(committed_view=False)
check("committed_view=False flag off", pool2.bpe_online_committed_view is False)

print("\n" + "=" * 60)
n_pass = sum(1 for _, ok in results if ok)
print(f"{n_pass}/{len(results)} checks passed")
assert n_pass == len(results), "SOME CHECKS FAILED"
print("ALL CHECKS PASSED")
