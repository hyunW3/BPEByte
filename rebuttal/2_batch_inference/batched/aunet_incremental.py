"""Exact O(1)-state incremental AU-Net decode boundary (word1:1@1 rule), same feed/prime interface as
fast_decode.OfficialRegexBoundary. Same state machine as
RegexFSMBoundary in ../../0_incremental_regex/decode/fast_decode.py, checked against the official full-buffer re-apply: 0 mismatches on 82,442 fuzz
positions, DCLM, despace, digit and punct runs.

State: previous char class, digit / punct run length (mod 3 decides a new start), whether a newline run is
absorbed by a punct match, pending UTF-8 bytes. Nothing grows with the buffer.
"""
import regex as re

_L, _N, _S = re.compile(r"\p{L}"), re.compile(r"\p{N}"), re.compile(r"\s")


class IncRegexBoundary:
    def __init__(self):
        self.reset()

    def reset(self):
        self.prev = None          # None (segment start) | 'L' | 'N' | 'P' | 'S'
        self.nrun = self.prun = 0
        self.absorb = False       # inside the [\r\n]* tail of a punct match
        self.pend = []
        self.need = 0

    def _cls(self, ch):
        if _S.match(ch):
            return 'S'
        if _N.match(ch):
            return 'N'
        if _L.match(ch):
            return 'L'
        return 'P'

    def _char(self, ch):
        c, out = self._cls(ch), 0
        if c == 'N':
            self.nrun = self.nrun + 1 if self.prev == 'N' else 1
            out = int(self.nrun % 3 == 1)
        elif c == 'P':
            self.prun = self.prun + 1 if self.prev == 'P' else 1
            out = int(self.prun % 3 == 1)
        elif c == 'S':
            nl = ch in "\r\n"
            if self.prev != 'S':                                  # first whitespace of a run
                self.absorb = (self.prev == 'P') and nl
                out = 1 if self.prev is not None else int(nl)     # (\S+?\s) end, or \s*[\r\n] start
            else:
                self.absorb = self.absorb and nl
                out = 0
        self.prev = c
        return out

    def feed(self, b):
        if b > 255:                                               # BOS/EOS: own patch
            self.reset()
            return 1
        if self.need == 0:
            n = 1 if b < 0x80 else 2 if b >> 5 == 6 else 3 if b >> 4 == 14 else 4 if b >> 3 == 30 else 1
            self.pend, self.need = [b], n - 1
        else:
            self.pend.append(b)
            self.need -= 1
        if self.need:
            return 0
        return self._char(bytes(self.pend).decode("utf-8", "replace"))

    def prime(self, seq):
        for b in seq:
            self.feed(b)
