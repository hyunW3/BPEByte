"""Add an upper bound on AU-Net (word*) patch length to the SVT snapshot regex_cutting.py.

Two new RegexArgs fields (default None = unchanged behaviour):
  word_max_chars : int  -- regex-quantifier cap. The word end-pattern (\\S+?\\s){gs} becomes
                           (?:\\S{1,L-1}\\s|\\S{L}){gs}: a word plus its trailing space is at most L
                           characters, a longer run of non-space characters is cut by the regex
                           every L characters (like the existing \\p{N}{1,3} / punct {1,3} caps).
  max_patch_bytes: int  -- fixed byte cap. After the word strategy's boundaries are computed, every
                           patch longer than K bytes gets extra boundaries every K bytes from its
                           start (snapped to the char holding that byte; ASCII is byte-exact).
                           The open tail after the last boundary is capped the same way.
Usage: python patch_maxlen.py <lingua>/apps/aunet/data/regex_cutting.py
"""
import sys

p = sys.argv[1]
s = open(p).read()


def sub(anchor, new, where="after"):
    global s
    assert s.count(anchor) == 1, (anchor[:80], s.count(anchor))
    s = s.replace(anchor, anchor + new if where == "after" else new + anchor)


# 1) RegexArgs fields
sub('''    bpe_online_placement: str = "before_root"
''', '''    # AU-Net patch-length caps (patch_maxlen.py, 2026-11-25). None -> no cap (all earlier runs).
    word_max_chars: Optional[int] = None    # regex quantifier cap on the word rule (characters)
    max_patch_bytes: Optional[int] = None   # fixed cap: split patches longer than K bytes every K bytes
''')

# 2) word pattern with the regex cap
old_word = '''            if strategy.startswith("word"):
                gs = int(args.strategy[strategy].split('@')[0])
                pat = (re.compile(NWORD_PUNCT_RE[0].format()), re.compile(NWORD_PUNCT_RE[1].format(gs=gs)))
                self.patterns.append(pat)
'''
new_word = '''            if strategy.startswith("word"):
                gs = int(args.strategy[strategy].split('@')[0])
                _wmax = getattr(args, "word_max_chars", None)
                if _wmax:
                    _wmax = int(_wmax)
                    assert _wmax >= 2, f"word_max_chars must be >= 2, got {_wmax}"
                    _end = r'(?:\\S{1,%d}\\s|\\S{%d}|\\s{%d}){%d}' % (_wmax - 1, _wmax, _wmax, gs)
                    logger.info(f"word_max_chars={_wmax}: word end pattern {_end}")
                else:
                    _end = NWORD_PUNCT_RE[1].format(gs=gs)
                pat = (re.compile(NWORD_PUNCT_RE[0].format()), re.compile(_end))
                self.patterns.append(pat)
'''
assert s.count(old_word) == 1
s = s.replace(old_word, new_word)

# 3) store the byte cap on the pool
sub('''        self.strategy = args.strategy
''', '''        self.max_patch_bytes = getattr(args, "max_patch_bytes", None)
        if self.max_patch_bytes:
            self.max_patch_bytes = int(self.max_patch_bytes)
            assert self.max_patch_bytes >= 1
            logger.info(f"max_patch_bytes={self.max_patch_bytes}: word patches split every "
                        f"{self.max_patch_bytes} bytes when longer")
''')

# 4) apply the byte cap to the word strategy's offsets
old_tail = '''            tmp_offsets.sort()
            offsets.append(tmp_offsets)
'''
new_tail = '''            tmp_offsets.sort()
            if self.max_patch_bytes and strat.startswith("word") and text:
                tmp_offsets = _cap_offsets_bytes(text, tmp_offsets, self.max_patch_bytes)
            offsets.append(tmp_offsets)
'''
assert s.count(old_tail) == 1
s = s.replace(old_tail, new_tail)

# 5) helper (module level, before RegexArgs)
sub('''@dataclass
class RegexArgs:
''', '''def _cap_offsets_bytes(text, offs, k):
    """Insert patch ends so that no patch (incl. the open tail) exceeds k bytes. `offs` are sorted
    CHARACTER indices of patch-final chars; the originals are kept unchanged (duplicates too)."""
    lb = map_codepoint_to_byte(text)              # char idx -> last byte idx
    n_bytes = int(lb[-1]) + 1
    add = []
    prev_b = -1                                    # last byte of the previous patch
    for o in sorted(set(int(x) for x in offs)) + [None]:
        end_b = n_bytes - 1 if o is None else int(lb[o])
        b = prev_b + k
        while b < end_b:
            add.append(int(np.searchsorted(lb, b, side="left")))
            b += k
        if o is not None:
            prev_b = end_b
    if not add:
        return offs
    return sorted(list(offs) + sorted(set(add) - set(int(x) for x in offs)))


''', where="before")

assert "import numpy as np" in s and "def map_codepoint_to_byte" in s
open(p, "w").write(s)
print("patched", p)
