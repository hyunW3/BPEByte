"""Greedy / backtracking byte-trie tokenizer for ONLINE BPEByte patch boundaries.

Paper mapping (BPEByte paper, Sec. 4): the trie is the ByteTrie of "Byte-trie
construction"; greedy mode implements OnlineBPE parsing -- Algorithm 1 (OnlineBPE
parsing) and Algorithm 2 (LongestTriePath) -- committing the traversed span plus the
dead-end byte per Eq. (bpe_root_boundary), with the one-byte patch overlap described
there. Figure "bytetrie_parse" traces a worked example on the input "BPEByte".

Ported from spacebyte_feasibility/bpe_tokenizer.py (ByteTrie). Unlike the offline real-BPE
boundaries (RegexPool._bpe_end_offsets -> get_token_offsets, full lookahead, rank-merge), the
trie produces a CAUSAL left-to-right segmentation that the autoregressive decoder can reproduce
byte-by-byte. Two modes:

  - "bt"  (longest_match_with_backtracking): commit the longest VALID vocab token, re-feed the
          over-consumed bytes. Valid tokens; matches spacebyte's `root:bt` ("br_bt") run.
  - None  (greedy): commit at the trie dead-end even if not a valid token; never re-feeds.
          Fully streaming, O(n).

Both are functions of the prefix alone (the "backtracking" only re-feeds ALREADY-SEEN bytes),
so a streaming generator reproduces the exact same boundaries used at training time. This is the
piece AU-Net's BPEByte was missing (it trained on offline real-BPE boundaries).
"""
from typing import List, Optional


class ByteTrie:
    """Trie for greedy left-to-right byte-sequence matching."""

    class Node:
        __slots__ = ["children", "is_token", "depth"]

        def __init__(self, depth: int = 0):
            self.children = {}
            self.is_token = False
            self.depth = depth

    def __init__(self):
        self.root = self.Node(depth=0)

    def insert(self, byte_seq: bytes) -> None:
        node = self.root
        for b in byte_seq:
            b = int(b)
            if b not in node.children:
                node.children[b] = self.Node(depth=node.depth + 1)
            node = node.children[b]
        node.is_token = True

    def longest_match_with_backtracking_tokenize_boundaries(self, byte_array) -> List[int]:
        """bt mode. Returns end positions (last byte index) of each token. Commit the longest
        VALID match; bytes consumed past it during the failed extension are re-fed."""
        boundaries: List[int] = []
        pos = 0
        n = len(byte_array)
        while pos < n:
            node = self.root
            longest_match = 1  # a single byte is always a valid token
            for i in range(pos, n):
                b = int(byte_array[i])
                if b not in node.children:
                    break
                node = node.children[b]
                if node.is_token:
                    longest_match = i - pos + 1
            else:
                if node.is_token:
                    longest_match = n - pos
            boundaries.append(pos + longest_match)
            pos += longest_match
        return boundaries

    def greedy_tokenize_boundaries(self, byte_array) -> List[int]:
        """greedy (mode=None). Commit ALL accumulated bytes at the trie dead-end (no
        backtracking, no re-feed). Patches may not be valid vocab tokens. Fully causal/O(n)."""
        boundaries: List[int] = []
        pos = 0
        n = len(byte_array)
        while pos < n:
            node = self.root
            longest_match = 1
            for i in range(pos, n):
                b = int(byte_array[i])
                if b in node.children:
                    node = node.children[b]
                else:
                    # >=1: a byte not in the trie root (e.g. a special token >=256 like BOS) gives
                    # i==pos -> i-pos==0 -> pos never advances -> infinite loop. Commit it as a
                    # 1-byte patch (matches bt-mode's min-advance of 1).
                    longest_match = max(1, i - pos)
                    break
            else:
                # A.1 fix: walk ran to end-of-array without a dead-end -> the final token is a
                # valid trie path. Close it (append its end = n) so the trailing patch is not
                # dropped. Mirrors bt-mode's else branch (:59-62), which already appends.
                longest_match = i - pos + 1
                boundaries.append(pos + longest_match)
                pos += longest_match
                continue
            boundaries.append(pos + longest_match)
            pos += longest_match
        return boundaries

    def first_token_tokenize_boundaries(self, byte_array) -> List[int]:
        """prefix_free mode (V6). Built for a PREFIX-FREE vocab (no kept token is a proper
        prefix of another -> accepting nodes are leaves): cut the INSTANT a token completes —
        uniquely decidable, no maximal-munch lookahead, never revised. A dead-end before any
        token commits the walked bytes greedy-style (>=1). Commitment lag is bounded by the
        longest kept token; appending bytes only ever extends the open tail walk."""
        boundaries: List[int] = []
        pos = 0
        n = len(byte_array)
        while pos < n:
            node = self.root
            length = None
            i = pos
            while i < n:
                nxt = node.children.get(int(byte_array[i]))
                if nxt is None:
                    length = max(1, i - pos)   # dead-end: commit walked prefix (>=1 byte)
                    break
                node = nxt
                i += 1
                if node.is_token:
                    length = i - pos           # first kept token completes -> cut instantly
                    break
            if length is None:
                length = n - pos               # ran off the end mid-walk: commit the tail
            boundaries.append(pos + length)
            pos += length
        return boundaries

    def root_stats_tokenize_boundaries(self, byte_array, stats, threshold: float = 0.5,
                                       default_p: float = 0.0, ctx_stats=None) -> List[int]:
        """CAUSAL before_root tokenization with NO next-byte lookahead. At each is_token node the
        commit-or-continue decision uses only the trie path so far (past bytes) + the precomputed
        `P(commit | node)` table: commit (go to root) iff P >= threshold. Mirrors bt's longest-match
        intent but decides causally instead of by hitting the dead-end one byte ahead -> leak-free.
        `stats`: marginal {token_bytes -> P}; `ctx_stats` (optional): {prev_byte||token_bytes -> P},
        consulted first using the byte BEFORE the current token (causally known) to cut over-
        segmentation, with backoff to marginal. Unknown nodes use `default_p` (continue, bt-like).
        Dead-end without a commit -> fall back to deepest is_token (the residual dead-end-observed
        decision, like bt's commit point)."""
        boundaries: List[int] = []
        pos, n = 0, len(byte_array)
        while pos < n:
            prev = int(byte_array[pos - 1]) if pos > 0 else None  # context: previous byte
            node = self.root
            path = bytearray()
            deepest = 1                     # longest-match fallback length (>=1)
            committed = None
            i = pos
            while i < n:
                b = int(byte_array[i])
                child = node.children.get(b)
                if child is None:
                    break
                node = child
                path.append(b)
                i += 1
                if node.is_token:
                    deepest = i - pos
                    p = None
                    if ctx_stats is not None and prev is not None:
                        p = ctx_stats.get(bytes([prev]) + bytes(path))  # P(commit | prev, node)
                    if p is None:
                        p = stats.get(bytes(path), default_p)           # backoff to marginal
                    if p >= threshold:
                        committed = i - pos   # causal commit at this is_token node
                        break
            length = max(1, committed if committed is not None else deepest)
            boundaries.append(pos + length)
            pos += length
        return boundaries

    def prefix_vocab_tokenize_boundaries(self, byte_array) -> List[int]:
        """prefix_vocab mode (V7). Walk from root; commit the longest prefix for which EVERY
        byte-prefix is a valid token (is_token=True), cutting at the FIRST node with is_token=False
        (or a trie dead-end). e.g. tokens {a,at,att,atte,attend}: 'attend' -> 'atten' is not a token
        so cut at 'n' -> patch 'atte', then continue. Causal (uses only past bytes + the trie);
        root placement. Like greedy but stops at the first non-token internal node, not the dead-end;
        never re-merges backward -> commit_margin 1."""
        boundaries: List[int] = []
        pos, n = 0, len(byte_array)
        while pos < n:
            node = self.root
            length = 0
            i = pos
            while i < n:
                child = node.children.get(int(byte_array[i]))
                if child is None or not child.is_token:
                    break
                node = child
                length = i - pos + 1
                i += 1
            if length == 0:
                length = 1
            boundaries.append(pos + length)
            pos += length
        return boundaries

    def boundaries(self, byte_array, mode: Optional[str] = "bt", stats=None,
                   threshold: float = 0.5, ctx_stats=None) -> List[int]:
        """Dispatch by mode. Returns token END positions (last byte index of each patch)."""
        if mode in (None, "", "greedy"):
            return self.greedy_tokenize_boundaries(byte_array)
        if mode == "bt":
            return self.longest_match_with_backtracking_tokenize_boundaries(byte_array)
        if mode == "prefix_free":
            return self.first_token_tokenize_boundaries(byte_array)
        if mode == "prefix_vocab":
            return self.prefix_vocab_tokenize_boundaries(byte_array)
        if mode == "root_stats":
            assert stats is not None, "root_stats mode needs a stats table"
            return self.root_stats_tokenize_boundaries(byte_array, stats, threshold, ctx_stats=ctx_stats)
        raise ValueError(f"unknown byte-trie mode={mode!r}")



def _placement_off(placement: str) -> int:
    """Byte offset for a patch-boundary placement. Deferred import keeps byte_trie importable on
    its own (regex_cutting imports this module, so a top-level import here would be circular)."""
    from apps.aunet.data.regex_cutting import _placement_off as _f
    return _f(placement)

class ByteTrieIncrementalParser:
    """Streaming patch-boundary parser for ONLINE-trained BPEByte generation.

    Drop-in replacement for RegexPool.BPEIncrementalBTParser (same feed / committed_levels /
    snapshot / restore / pos_at_root interface used by apps/aunet/generate_bt.py:online_bt_loop),
    but its boundaries come from the causal ByteTrie (matching the online TRAINING boundaries)
    instead of offline real-BPE. `mode` is "bt" (longest-match + backtracking) or "greedy".

    Like the real-BPE parser it re-tokenizes a bounded window each byte and commits all but the
    last `commit_margin` token-ends (held speculative, since bt can re-merge backward); the
    online loop resyncs its mask from committed_levels() each step and rolls back on the earliest
    pre-sample change. After finalize() the committed levels equal the batch ByteTrie boundaries.
    Placement is before_root (boundary on the last byte of each token), matching AU-Net's bpe_br.
    """

    def __init__(self, trie: ByteTrie, mode: str = "bt", window: int = 8192, commit_margin: int = 2,
                 placement: str = "before_root"):
        # window is the FLOOR for the effective window; _recompute uses max(window, len(buf)) so the
        # window always covers the whole input and never slides (never restarts mid-token). Default
        # 8192 == model seq_len. Defense-in-depth on top of _recompute's committed-boundary anchoring.
        self.trie = trie
        self.mode = None if mode in (None, "", "greedy") else mode
        self.window = window
        # greedy and prefix_free never re-merge backward, so 1 speculative token-end
        # suffices; bt needs 2. `min` rather than a flat 1 so an explicit commit_margin=0 gets
        # through: under greedy + ROOT placement a boundary is final the instant the byte arrives
        # (byte t starts a patch iff it cannot extend the current trie path), so holding even one
        # token-end speculative commits every boundary one token late relative to training.
        # NOTE: do NOT pass 0. `_recompute` indexes `ends_local[-self.commit_margin]`, and in Python
        # `-0 == 0`, so margin 0 commits only up to the FIRST boundary instead of all of them. Even
        # with that fixed it would commit the window's trailing-close mark, which under root
        # placement marks every newest byte -- the cached-path all-boundary bug, not the causal rule.
        # The exact causal decode for greedy+root is the trie cursor (RegexPool._inc_feed), not margin 0.
        self.commit_margin = (max(1, min(1, commit_margin))
                              if self.mode in (None, "prefix_free", "prefix_vocab")
                              else commit_margin)
        # "before_root" -> boundary on the token's last byte (e-1); "root" -> next-token start (e).
        # Must match the training mask placement (RegexPool.bpe_online_placement).
        self.placement = placement
        self.buf: List[int] = []
        self.levels: List[int] = []
        self._committed = 0

    def _window_mask(self, window: List[int]) -> List[int]:
        ends = self.trie.boundaries(window, mode=self.mode)  # end-EXCLUSIVE token lengths
        lm = [0] * len(window)
        off = _placement_off(self.placement)
        for e in ends:
            if 0 < e <= len(window):
                lm[min(e - off, len(window) - 1)] = 1  # before_root: e-1; root: e (clamped)
        return lm

    def _recompute(self, final: bool) -> None:
        while len(self.levels) < len(self.buf):
            self.levels.append(0)
        # Effective window = max(input length so far, self.window): the window always spans the
        # WHOLE input, so it never slides past a token start and never restarts mid-token.
        # self.window (8192 == seq_len) is the floor; for inputs longer than that the window grows
        # to cover them -> raw_start is always 0 here. The committed-boundary anchoring below is a
        # backstop that keeps correctness if a smaller effective window is ever reintroduced.
        raw_start = max(0, len(self.buf) - max(self.window, len(self.buf)))
        # B3 backstop: greedy/longest-match is MEMORYLESS at a token boundary (it restarts at the
        # trie root), so re-tokenizing from a real token START reproduces the true boundaries for
        # every byte after it. A fixed-offset `raw_start` would land MID-token, so greedy from there
        # would disagree near the window's leading edge and REWRITE already-committed boundaries (the
        # >window retraction artifact). Anchor `start` to the last committed token-start <= raw_start
        # -> committed boundaries are never rewritten (0 retraction on arbitrarily long sequences).
        start = 0
        if raw_start > 0 and self._committed > 0:
            off = _placement_off(self.placement)  # root mark == token start; before_root +1
            for i in range(min(raw_start, self._committed - 1), -1, -1):
                if self.levels[i] > 0:
                    cand = i + off
                    if cand <= raw_start:
                        start = cand
                        break
        lm = self._window_mask(self.buf[start:])
        ends_local = [i for i, v in enumerate(lm) if v > 0]
        if not ends_local:
            return
        if final:
            stable_upper_local = len(lm)
        else:
            if len(ends_local) <= self.commit_margin:
                return
            stable_upper_local = ends_local[-self.commit_margin]  # exclusive bound
        for i in range(start, start + stable_upper_local):
            if i < len(self.levels):
                # Preserve the already-committed boundary AT the anchor: for root placement the
                # anchor IS a marked token-start, but the sub-tokenization can't re-derive a mark at
                # its own local-0 (no preceding token), so writing lm[0] would erase it.
                if i == start and start > 0:
                    continue
                self.levels[i] = lm[i - start]
        self._committed = max(self._committed, start + stable_upper_local)

    @property
    def pos_at_root(self) -> int:
        return self._committed

    def feed(self, byte: int) -> int:
        self.buf.append(int(byte))
        self._recompute(final=False)
        return self._committed

    def finalize(self) -> List[int]:
        self._recompute(final=True)
        return list(self.levels)

    def committed_levels(self) -> List[int]:
        return list(self.levels[: self._committed])

    def snapshot(self):
        return (list(self.buf), list(self.levels), self._committed)

    def restore(self, snap) -> None:
        buf, levels, committed = snap
        self.buf = list(buf)
        self.levels = list(levels)
        self._committed = committed


def build_byte_trie_from_tokenizer(bpe_tokenizer) -> ByteTrie:
    """Build a ByteTrie from a BPE tokenizer's vocabulary.

    Supports AU-Net's TikTokenTokenizer (wraps a tiktoken Encoding at `.tkt_model`) and a raw
    tiktoken Encoding. Every single byte 0..255 is inserted so the trie is total.
    """
    trie = ByteTrie()
    # AU-Net HFOffsetTokenizer (HF tokenizer.json, e.g. Qwen) recovers RAW token bytes
    # itself (ByteLevel-aware); prefer it so byte-level BPE vocabs map to correct byte sequences.
    if hasattr(bpe_tokenizer, "iter_token_bytes"):
        for token_bytes in bpe_tokenizer.iter_token_bytes():
            if token_bytes:
                trie.insert(token_bytes)
        for b in range(256):
            trie.insert(bytes([b]))
        return trie
    enc = getattr(bpe_tokenizer, "tkt_model", bpe_tokenizer)  # unwrap AU-Net TikTokenTokenizer
    if hasattr(enc, "decode_single_token_bytes") and hasattr(enc, "n_vocab"):
        for token_id in range(enc.n_vocab):
            try:
                token_bytes = enc.decode_single_token_bytes(token_id)
            except Exception:
                continue
            if token_bytes:
                trie.insert(token_bytes)
    elif hasattr(enc, "get_vocab"):  # raw HF fast tokenizer fallback (non-byte-level)
        for tok, _ in enc.get_vocab().items():
            bs = tok.encode("utf-8", errors="ignore")
            if bs:
                trie.insert(bs)
    else:
        raise TypeError(f"don't know how to read vocab from {type(bpe_tokenizer)}")
    for b in range(256):
        trie.insert(bytes([b]))
    return trie


def build_byte_trie_from_token_bytes(token_bytes_list) -> ByteTrie:
    """Build a trie from an explicit token list (V6 prefix-free vocab). Single bytes are NOT
    auto-inserted: the first_token walk's dead-end fallback covers uncovered bytes, and
    inserting all 256 singles would make every byte an instant cut under first-match."""
    trie = ByteTrie()
    for tb in token_bytes_list:
        if tb:
            trie.insert(tb)
    return trie
