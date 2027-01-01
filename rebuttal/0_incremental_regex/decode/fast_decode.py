"""Static-shape, sync-free decode steps for BPEByte (hierarchical) and Llama, capturable as CUDA graphs.

Why: the eager generators (apps/aunet/generate.py, apps/main/generate.py) launch 500-1850 kernels per
decoded byte and force 50-85 host<->device syncs (`if nb > 0`, `nonzero`, boolean indexing,
`.tolist()`), so the GPU idles most of each step. Here every step has fixed shapes and no
data-dependent Python branch on GPU values:

  * The patch boundary of byte t comes from `IncGreedyRoot` on the CPU (greedy + root placement is
    decided the moment byte t arrives), so the "trunk or not" branch is a CPU decision and picks
    one of two pre-captured graphs: `byte` (encoder -> up -> decoder -> head) or
    `patch` (encoder -> down -> trunk -> up -> decoder -> head).
  * Positions, KV-cache write offsets and attention masks are device tensors updated in place, so a
    graph replays without re-reading them on the host.
  * The only host sync per step is reading the sampled byte, which the parser needs anyway.

The modules called are the model's own (embed_bytes, CausalTransformer stacks, SimpleTransition
down/up, output head), so the math is the training forward's; the prefill and KV caches come
from the existing generator.
"""
import time
from typing import List, Optional

import torch

from lingua.transformer import Attention


class IncGreedyRoot:
    """OnlineBPE greedy (no backtracking) + root placement, O(1) per byte.

    Byte t starts a patch iff it cannot extend the current trie path, which is known as soon as t
    arrives. Matches RegexPool.get_levels_mask on every interior position (checked on 65k bytes).
    """

    def __init__(self, trie):
        self.root = trie.root
        self.node = None

    def feed(self, b: int) -> int:
        if self.node is not None and b in self.node.children:
            self.node = self.node.children[b]
            return 0
        self.node = self.root.children.get(b) if b < 256 else None
        return 1

    def prime(self, byte_seq: List[int]):
        """Consume a prompt (specials such as BOS are their own patch and reset the walk)."""
        for b in byte_seq:
            self.feed(b)


class RegexWindowBoundary:
    """AU-Net (regex word pooling) boundary of the newest byte at O(window) per byte.

    The eager generator decides byte t by re-running the regex mask over the WHOLE buffer and
    keeping the last element. The rules are local (word-final space, 1-3 digit / punct groups,
    whitespace before a newline), so the same last element comes out of a short tail of the
    buffer; the tail starts right after a whitespace byte so no word or group is cut. Same
    feed/prime interface as IncGreedyRoot.
    """

    def __init__(self, regex_pool, window: int = 64):
        self.pool, self.window = regex_pool, window
        self.buf: List[int] = []

    def _tail(self):
        lo = max(0, len(self.buf) - self.window)
        while lo > 0 and self.buf[lo - 1] not in (32, 9, 10, 13):
            lo -= 1
        return self.buf[lo:]

    def feed(self, b: int) -> int:
        self.buf.append(b)
        return int(self.pool.get_levels_mask(self._tail())[-1] > 0)

    def prime(self, byte_seq: List[int]):
        self.buf = list(byte_seq)


class RegexFSMBoundary:
    """AU-Net regex word pooling (strategy word1: 1@1, NWORD_PUNCT_RE) boundary of the newest byte
    as an O(1) finite-state machine: same decision as OfficialRegexBoundary (last element of the
    full-buffer mask) without re-running the regex. State: previous char class, digit / punct run
    length mod 3, pending UTF-8 bytes. Verified equal to OfficialRegexBoundary on 82k fuzzed bytes,
    DCLM, whitespace-free and digit/punct stress inputs (an earlier variant; not used for the reported numbers)."""

    def __init__(self, regex_pool=None):
        import regex as _re
        self._S, self._N, self._L = _re.compile(r"\s"), _re.compile(r"\p{N}"), _re.compile(r"\p{L}")
        self.reset()

    def reset(self):
        self.prev = None                  # None (segment start) | 'L' | 'N' | 'P' | 'S'
        self.nrun = self.prun = 0
        self.pend, self.need = [], 0

    def _char(self, ch):
        c = 'S' if self._S.match(ch) else 'N' if self._N.match(ch) else 'L' if self._L.match(ch) else 'P'
        out = 0
        if c == 'N':
            self.nrun = self.nrun + 1 if self.prev == 'N' else 1
            out = int(self.nrun % 3 == 1)              # \p{N}{1,3} chunk start
        elif c == 'P':
            self.prun = self.prun + 1 if self.prev == 'P' else 1
            out = int(self.prun % 3 == 1)              # [^\s\p{L}\p{N}]{1,3} chunk start
        elif c == 'S' and self.prev != 'S':            # first whitespace of a run
            out = 1 if self.prev is not None else int(ch in "\r\n")   # (\S+?\s) end / \s*[\r\n] start
        self.prev = c
        return out

    def feed(self, b: int) -> int:
        if b > 255:                                    # BOS/EOS: its own patch, text segment restarts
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

    def prime(self, byte_seq: List[int]):
        self.reset()
        for b in byte_seq:
            self.feed(b)


class RegexMinTailBoundary:
    r"""AU-Net (regex word pooling, word1) boundary of the newest byte t from the shortest safe tail:
    the official regex is applied to buf[lo:], where lo is just after the last ASCII whitespace that keeps
    byte t-1 inside the tail (lo <= t-1), or 0 if there is none. Why this is enough (word1 rule):
      * the tail starts right after whitespace, so the non-whitespace run containing t (digit / punct runs
        are grouped in threes from the run start) is never cut, the regex scan is in sync (whitespace starts
        no digit / punct / \S+? match), and the tail starts on a UTF-8 character boundary;
      * t-1 is inside the tail, so t is never the tail's first byte: the space/newline cases, which depend on
        whether t-1 is whitespace, see the same neighbour as the full re-application.
      * the tail never starts on a UTF-8 continuation byte (0x80-0xBF). On valid UTF-8 this never happens after
        ASCII whitespace; on invalid bytes the official decoder trims leading continuation bytes of the string it is
        given and maps the rest to U+FFFD, which the rule groups in threes like punctuation, so a tail starting
        there would shift that grouping (without this condition: 503 mismatches on 104K stress bytes; the 64-byte
        window had 31; with it: 0).
    Same feed/prime interface as RegexWindowBoundary; lo never moves left, but it is recomputed here (the
    walk back is one word long on text with whitespace)."""

    WS = (32, 9, 10, 13)

    def __init__(self, regex_pool):
        self.pool = regex_pool
        self.buf: List[int] = []

    def _tail(self):
        lo = max(0, len(self.buf) - 2)                       # index of byte t-1
        while lo > 0 and (self.buf[lo - 1] not in self.WS or 0x80 <= self.buf[lo] < 0xC0):
            lo -= 1                                          # also never start on a UTF-8 continuation byte
        return self.buf[lo:]

    def feed(self, b: int) -> int:
        self.buf.append(b)
        return int(self.pool.get_levels_mask(self._tail())[-1] > 0)

    def prime(self, byte_seq: List[int]):
        self.buf = list(byte_seq)


class OfficialRegexBoundary:
    """AU-Net's released decode-time boundary rule (facebookresearch/lingua apps/aunet,
    RegexPool.get_levels_mask_gen with the default regex_buffer_size=None): every new byte re-runs
    the regex mask over the WHOLE buffer and keeps the last element, O(buffer) per byte.
    RegexWindowBoundary is our bounded-tail variant of the same rule (not in the release)."""

    def __init__(self, regex_pool):
        self.pool = regex_pool
        self.buf: List[int] = []

    def feed(self, b: int) -> int:
        self.buf.append(b)
        return int(self.pool.get_levels_mask(list(self.buf))[-1] > 0)

    def prime(self, byte_seq: List[int]):
        self.buf = list(byte_seq)


def _attention_modules(model):
    return [m for m in model.modules() if isinstance(m, Attention)]


# Generator-owned KVCache of every Attention module, so a stack can swap in its own (smaller)
# cache for decoding and hand the original back before the generator's next prefill.
_GEN_CACHES = {}


def restore_generator_caches(model):
    for a in _attention_modules(model):
        if id(a) in _GEN_CACHES:
            a.kv_cache = _GEN_CACHES[id(a)]


class _SlotCache(torch.nn.Module):
    """KV cache written at a slot chosen by the owning _Stack (compact or ring layout).
    An nn.Module only because Attention registers `kv_cache` as a child module."""

    def __init__(self, like, cap: int, slot: torch.Tensor):
        super().__init__()
        b, _, h, d = like.k_cache.shape
        self.k_cache = like.k_cache.new_zeros(b, cap, h, d)
        self.v_cache = like.v_cache.new_zeros(b, cap, h, d)
        self.slot = slot
        self.offset = None

    def update(self, k_val, v_val, tok_idx):
        self.k_cache.index_copy_(1, self.slot, k_val)
        self.v_cache.index_copy_(1, self.slot, v_val)
        return self.k_cache, self.v_cache


class _Stack:
    """One KV-cached stack (encoder / trunk / decoder / flat LM) at batch 1, static state.

    layout:
      full    : the generator's cache (max_tokens slots, slot = position) - attention reads all of it
      compact : own cache of `cap` slots, slot = position (trunk: positions are patch indices, so
                cap ~ #patches instead of #bytes)
      ring    : own cache of span+1 slots, slot = position % (span+1) (sliding-window stacks: every
                key the window can see is still resident, nothing older is read)
    """

    def __init__(self, model, max_tokens: int, device, train_window: bool = False,
                 layout: str = "full", cap: Optional[int] = None):
        self.model = model
        self.tok_id = torch.zeros(1, dtype=torch.long, device=device)
        self.window = getattr(model, "sliding_window", None)
        # The eager generator keeps keys with q - k <= window (window+1 keys); training's xformers
        # LocalAttentionFromBottomRightMask(window_left=window-1) keeps window keys.
        self.span = None if self.window is None else (self.window - 1 if train_window else self.window)
        if layout == "ring":
            assert self.span is not None, "ring layout needs a sliding window"
            cap = self.span + 1
        self.layout, self.cap = layout, (cap or max_tokens)
        self.kv_pos = torch.arange(self.cap, device=device).unsqueeze(0)  # position held by each slot
        self.slot = torch.zeros(1, dtype=torch.long, device=device)
        self.caches = None

    def attach(self):
        """Copy the generator's prefilled K/V into this stack's own cache and swap it in."""
        if self.layout == "full":
            return
        attns = _attention_modules(self.model)
        for a in attns:
            _GEN_CACHES.setdefault(id(a), a.kv_cache)
        if self.caches is None:
            self.caches = [_SlotCache(_GEN_CACHES[id(a)], self.cap, self.slot) for a in attns]
        n = int(self.tok_id)  # prompt length in this stack's units (host read at load time only)
        if self.layout == "compact":
            assert n < self.cap, f"compact cache too small: {n} >= {self.cap}"
            src = torch.arange(n, device=self.slot.device)
            self.kv_pos.copy_(torch.arange(self.cap, device=self.slot.device).unsqueeze(0))
            dst = src
        else:
            src = torch.arange(max(0, n - self.cap), n, device=self.slot.device)
            dst = src % self.cap
            self.kv_pos.fill_(-1)  # -1 = empty slot
            self.kv_pos[0, dst] = src
        for a, c in zip(attns, self.caches):
            g = _GEN_CACHES[id(a)]
            c.k_cache[:, dst] = g.k_cache[:, src]
            c.v_cache[:, dst] = g.v_cache[:, src]
            a.kv_cache = c

    def mask(self):
        t = self.tok_id.unsqueeze(1)
        m = t >= self.kv_pos
        if self.layout == "ring":
            m = m & (self.kv_pos >= 0)
        if self.span is not None:
            m = m & ((t - self.span) <= self.kv_pos)
        return m

    def __call__(self, x, **kw):
        if self.layout == "ring":
            self.slot.copy_(self.tok_id.remainder(self.cap))
            self.kv_pos.index_copy_(1, self.slot, self.tok_id.unsqueeze(0))
        elif self.layout == "compact":
            self.slot.copy_(self.tok_id)
        out = self.model(x, tok_idx=self.tok_id, mask=self.mask(), attn_impl="sdpa", **kw)
        self.tok_id.add_(1)
        return out


class _GraphPair:
    """Capture `fns` (no-arg callables mutating static buffers) as CUDA graphs; replay by name."""

    def __init__(self, fns: dict, snapshot, restore, compile_fns: bool = False):
        if compile_fns:
            fns = {k: torch.compile(f, dynamic=False) for k, f in fns.items()}
        state = snapshot()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                for f in fns.values():
                    f()
        torch.cuda.current_stream().wait_stream(side)
        self.graphs = {}
        pool = None
        for k, f in fns.items():
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool):
                f()
            pool = g.pool()
            self.graphs[k] = g
        torch.cuda.synchronize()
        restore(state)

    def __call__(self, name):
        self.graphs[name].replay()


class FastBPEByte:
    """Batch-1 decode for a 1-level HierarchicalTransformer, after `gen.prefill(...)`."""

    def __init__(self, gen, regex_pool, mode: str = "eager", norm_head: bool = True,
                 train_window: bool = False, trunk_compact: bool = False, local_ring: bool = False,
                 trunk_cap: Optional[int] = None, parser_factory=None):
        """mode: eager | graph | compile. trunk_compact: trunk KV cache sized in patches
        (`trunk_cap`) instead of bytes. local_ring: encoder/decoder KV caches as window+1 rings."""
        assert len(gen.encoders) == 1, "1-level hierarchy only"
        m = gen.model
        dev = next(m.parameters()).device
        self.gen, self.model, self.mode = gen, m, mode
        self.norm_head = norm_head
        T = gen.max_tokens
        loc = "ring" if local_ring else "full"
        self.enc = _Stack(m.encoders[0], T, dev, train_window, layout=loc)
        self.trunk = _Stack(m.trunk, T, dev, train_window,
                            layout="compact" if trunk_compact else "full",
                            cap=trunk_cap if trunk_compact else None)
        self.dec = _Stack(m.decoders[0], T, dev, train_window, layout=loc)
        self.trunk_used = 0  # CPU count of trunk positions, guards the compact cache
        self.trans = m.transitions[0]
        self.max_pos = getattr(self.trans, "max_pos", 16)
        self.add_res = m.adding_residuals[0]
        # boundary of each new byte: OnlineBPE greedy-root trie walk (BPEByte) by default; AU-Net
        # passes `lambda: RegexWindowBoundary(regex_pool)`
        self.parser_factory = parser_factory or (lambda: IncGreedyRoot(regex_pool.byte_trie))
        self.parser: Optional[IncGreedyRoot] = None

        self.tok = torch.zeros(1, 1, dtype=torch.long, device=dev)
        self.zero_idx = torch.zeros(1, 1, dtype=torch.long, device=dev)
        self.pos = torch.zeros(1, dtype=torch.long, device=dev)
        self.res = torch.zeros(1, m.encoders[0].dim, dtype=gen.dtype, device=dev)
        self.trunk_out = torch.zeros(1, m.trunk.dim, dtype=gen.dtype, device=dev)
        self.next_tok = torch.zeros(1, 1, dtype=torch.long, device=dev)
        self.offset0 = torch.zeros(1, dtype=torch.long, device=dev)
        self.freqs = m.encoders[0].rope_embeddings.freqs_cis  # unused by down/up on this path
        self.logits = None
        self.graphs = None

    # ---- state ----
    def load_from_prefill(self, prompt_bytes: List[int]):
        g = self.gen
        self.enc.tok_id.copy_(g.encoders[0].current_tok_id)
        self.trunk.tok_id.copy_(g.trunk.current_tok_id)
        self.dec.tok_id.copy_(g.decoders[0].current_tok_id)
        self.pos.copy_(g.position_cache[0])
        self.res.copy_(g.residual_cache[0])
        self.trunk_out.copy_(g.decoder_cache[-1])
        for a in _attention_modules(self.model):
            a.kv_cache.offset = self.offset0  # batch 1: single doc at cache offset 0
        self._attach()
        self.trunk_used = int(self.trunk.tok_id)
        self.parser = self.parser_factory()
        self.parser_s = 0.0
        self.parser.prime(prompt_bytes)
        if self.mode in ("graph", "compile") and self.graphs is None:
            self.graphs = _GraphPair({"byte": self._step_byte, "patch": self._step_patch},
                                     self._snapshot, self._restore,
                                     compile_fns=(self.mode == "compile"))
            self._attach()  # capture warm-up wrote into the (ring) caches: copy the prefill back

    def _attach(self):
        for s in (self.enc, self.trunk, self.dec):
            s.attach()

    def _snapshot(self):
        bufs = [self.enc.tok_id, self.trunk.tok_id, self.dec.tok_id, self.pos, self.res,
                self.trunk_out, self.tok]
        return [b.clone() for b in bufs]

    def _restore(self, saved):
        bufs = [self.enc.tok_id, self.trunk.tok_id, self.dec.tok_id, self.pos, self.res,
                self.trunk_out, self.tok]
        for b, s in zip(bufs, saved):
            b.copy_(s)

    # ---- static step bodies (no host reads) ----
    def _encode(self):
        x = self.enc(self.model.embed_bytes(self.tok))
        self.res.copy_(x[0])
        return x

    def _patch(self, x):
        self.pos.zero_()
        xd = self.trans.down(x, None, self.freqs, self.zero_idx, self.pos.unsqueeze(0))
        self.trunk_out.copy_(self.trunk(xd)[0])

    def _decode(self):
        res = self.res.unsqueeze(0)
        x = self._up(self.trunk_out.unsqueeze(0))
        if self.add_res:
            x = res + x
        y = self.dec(x)
        self.pos.add_(1).remainder_(self.max_pos)
        h = self.model.vocab_norm(y) if self.norm_head else y
        logits = self.model.vocab(h)[..., : self.model.vocab_size]
        if self.logits is None:
            self.logits = torch.empty_like(logits)  # static output buffer (shared by both graphs)
        self.logits.copy_(logits)
        self.next_tok.copy_(logits[:, -1].argmax(-1, keepdim=True))
        self.tok.copy_(self.next_tok)  # free-running: next input is the sample

    def _up(self, x):
        """SimpleTransition.up (repeat + indexed_matmul, generation branch) without IndexedMatMul's
        per-position `torch.where` loop (16 nonzero syncs per byte, not capturable): one byte uses
        one weight slice W[position], gathered on device."""
        t = self.trans
        if hasattr(t, "up_norm"):
            x = t.up_norm(x)
        if not t.indexed_matmul:
            return t.trans_up(x + t.pos_encoding(self.pos.unsqueeze(0)))
        xi = t.indexed_norm(x) if hasattr(t, "indexed_norm") else x
        w = t.indexed_linear.weight.index_select(0, self.pos)          # [1, out, in]
        return t.trans_up(x) + torch.matmul(xi, w.transpose(1, 2))    # [1, 1, out]

    def _step_byte(self):
        self._encode()
        self._decode()

    def _step_patch(self):
        self._patch(self._encode())
        self._decode()

    # ---- public ----
    def step(self, byte: Optional[int] = None) -> int:
        """Advance one byte. `byte`=None feeds the previous sample (free-running); an int teacher-
        forces it. Returns the sampled next byte (one host sync)."""
        if byte is not None:
            self.tok.fill_(byte)
            b = byte
        else:
            b = self._last
        _t0 = time.perf_counter()
        boundary = self.parser.feed(b)
        self.parser_s += time.perf_counter() - _t0
        if boundary:
            self.trunk_used += 1
            assert self.trunk.layout != "compact" or self.trunk_used <= self.trunk.cap, \
                "compact trunk KV cache full: raise trunk_cap"
        if self.graphs is not None:
            self.graphs("patch" if boundary else "byte")
        elif boundary:
            self._step_patch()
        else:
            self._step_byte()
        self.last_boundary = boundary
        self._last = int(self.next_tok.item())
        return self._last

    def set_first(self, byte: int):
        """The byte sampled from the prefill logits (input of the first decode step)."""
        self._last = byte
        self.tok.fill_(byte)


class FastLlama:
    """Batch-1 decode for apps/main LMTransformer, after `gen.prefill(...)`."""

    def __init__(self, gen, mode: str = "eager"):
        m = gen.model
        dev = next(m.parameters()).device
        self.gen, self.model, self.mode = gen, m, mode
        self.lm = _Stack(m, gen.max_tokens, dev)
        self.lm.window = None  # the eager generator applies no window either
        self.tok = torch.zeros(1, 1, dtype=torch.long, device=dev)
        self.next_tok = torch.zeros(1, 1, dtype=torch.long, device=dev)
        self.offset0 = torch.zeros(1, dtype=torch.long, device=dev)
        self.logits = None
        self.graphs = None

    def load_from_prefill(self):
        self.lm.tok_id.copy_(self.gen.current_tok_id)
        for a in _attention_modules(self.model):
            a.kv_cache.offset = self.offset0
        if self.mode in ("graph", "compile") and self.graphs is None:
            self.graphs = _GraphPair({"tok": self._step}, self._snapshot, self._restore,
                                     compile_fns=(self.mode == "compile"))

    def _snapshot(self):
        return [self.lm.tok_id.clone(), self.tok.clone()]

    def _restore(self, s):
        self.lm.tok_id.copy_(s[0])
        self.tok.copy_(s[1])

    def _step(self):
        logits = self.lm(self.tok)
        if self.logits is None:
            self.logits = torch.empty_like(logits)
        self.logits.copy_(logits)
        self.next_tok.copy_(logits[:, -1].argmax(-1, keepdim=True))
        self.tok.copy_(self.next_tok)

    def step(self, tok: Optional[int] = None) -> int:
        if tok is not None:
            self.tok.fill_(tok)
        if self.graphs is not None:
            self.graphs("tok")
        else:
            self._step()
        return int(self.next_tok.item())

    def set_first(self, tok: int):
        self.tok.fill_(tok)
