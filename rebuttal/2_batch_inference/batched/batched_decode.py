"""Batched (B streams in lock-step) static decode for the 1-level hierarchical byte models (BPEByte,
AUNet) and the subword Transformer, captured as CUDA graphs. Batch-B extension of inference_speed/fast_decode.py.

Every stream advances one unit (byte / token) per step. For the byte models the streams disagree on
which of them closes a patch at a given step, so a step is

    host : B boundary parsers (CPU) -> rows that close a patch, idx (k of them), padded to a bucket K
    H2D  : one copy of [input bytes | boundary mask | idx] into a static device buffer
    graph: encoder (B rows) -> trunk on the K gathered rows (gathered trunk) -> decoder + head (B rows)
    D2H  : the B argmaxes (one host sync, as at batch 1)

`bucket="pow2"` captures K in {0, 1, 2, 4, ..., B}; padding rows point at a scratch row (index B) of
every trunk buffer, so they never touch a real stream. `bucket="dense"` always uses K=B whenever any
stream closes a patch: the cost of running the trunk on the whole batch (lock-step dense baseline).

Caches: encoder / decoder K/V are [B, window+1] rings with one shared write slot (all streams sit at
the same byte position: prompts are trimmed to equal byte length); trunk K/V are [B+1, cap] with a
per-row patch position (streams have different patch counts). Per-row RoPE positions use the [B, S]
freqs path of lingua.transformer.reshape_for_broadcast.

The modules called are the model's own, as in fast_decode.py; at B=1 the step is the batch-1 step.
"""
import os
import sys
from typing import List, Optional

import torch

# fast_decode.py with the AUNet min_tail boundary (superset of inference_speed/fast_decode.py)
sys.path.insert(0, os.environ.get("FAST_DECODE_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "0_incremental_regex", "decode")))
from fast_decode import _GEN_CACHES, _GraphPair, _Stack, _attention_modules  # noqa: E402

torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 256)
if hasattr(torch._dynamo.config, "recompile_limit"):
    torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 256)


# ---- row-gathered single-query attention for the trunk ---------------------------------------------
# Trunk rows idx (K of them) attend only to their own cache rows. Materialising k_cache[idx] would copy
# ~9 MB per row per layer, so _RowCache.update returns the full [R, ...] caches and
# scaled_dot_product_attention sees key.shape[0] = R != query.shape[0] = K, which routes the call here
# (no other caller produces that). The gather is folded into two fused reductions, q.K^T over D and
# p.V over the keys; K is stored [R, H, cap, D] and V transposed [R, H, D, cap], so both reductions run
# over a contiguous axis and every cached key / value of the K rows is read once. Every other attention
# call (local stacks, Transformer) goes to the current scaled_dot_product_attention (decode_kernels'
# matmul path with DK=1), on caches stored [B, H, S, D] so that path needs no copy at any B.
_PW = {"idx": None}

# Ablation switches (env, read at import): each reverts one difference to the batch-1 paper path
# (fast_decode.py). Defaults = the batched decoder as used for the sweeps.
#   BD_UP=paper        up projection: index_select(W, pos) + strided matmul (paper) instead of fused gather-reduce
#   BD_TRUNK_ATTN=sdpa trunk attention: materialise k_cache[idx] and call scaled_dot_product_attention (paper kernel)
#   BD_TRUNK_ATTN=flash trunk attention (Transformer: every layer) via flash_attn_with_kvcache on the per-row
#                      caches, the kernel of H-Net's released main network; needs bucket=paper BD_LOCAL=bshd
#   BD_LOCAL=bshd      local K/V caches stored [B, S, H, D] (paper layout) instead of [B, H, S, D]
#   BD_FUSE=1          compile each bucket's whole step as one function (paper) instead of enc / trunk / dec apart
_ABL = {k: os.environ.get(k, d) for k, d in (("BD_UP", "fused"), ("BD_TRUNK_ATTN", "row"),
                                            ("BD_LOCAL", "bhsd"), ("BD_FUSE", "0"))}


def _row_attn_math(q, k, v, mask, idx):
    kk = k[idx].float()                                              # [K, H, cap, D]
    s = (q.float() * kk).sum(-1) * (q.shape[-1] ** -0.5)             # [K, H, cap]
    if mask is not None:
        s = s.masked_fill(~mask.reshape(mask.shape[0], 1, mask.shape[-1]), float("-inf"))
    p = torch.softmax(s, -1)
    vt = v[idx].transpose(-1, -2).float()                            # [K, H, D, cap], contiguous
    return (p.unsqueeze(2) * vt).sum(-1).unsqueeze(2).to(q.dtype)    # [K, H, 1, D]


_row_attn_c = torch.compile(_row_attn_math, dynamic=False)
_prev_sdpa = None


def _sdpa_rows(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kw):
    if key.shape[0] != query.shape[0] and _PW["idx"] is not None:
        assert query.shape[-2] == 1 and dropout_p == 0.0 and scale is None and not is_causal and not kw
        return _row_attn_c(query, key, value, attn_mask, _PW["idx"][: query.shape[0]])
    return _prev_sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal,
                      scale=scale, **kw)


def install_row_attention():
    """Wrap whatever scaled_dot_product_attention is current (decode_kernels' or PyTorch's)."""
    global _prev_sdpa
    import torch.nn.functional as F
    if F.scaled_dot_product_attention is _sdpa_rows:
        return
    _prev_sdpa = F.scaled_dot_product_attention
    F.scaled_dot_product_attention = _sdpa_rows


class pw_off:
    """Kept for the bench's batch-1 reference runs (the row path never triggers at equal batch sizes)."""

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass


def _register(model):
    for a in _attention_modules(model):
        _GEN_CACHES.setdefault(id(a), a.kv_cache)


def buckets(B: int, mode: str) -> List[int]:
    if mode in ("dense", "paper"):
        return [0, B]
    ks, k = [0], 1
    while k < B:
        ks.append(k)
        k *= 2
    return ks + [B]


def _SharedCache_bshd():
    return _ABL["BD_LOCAL"] == "bshd"


class _SharedCache(torch.nn.Module):
    """K, V stored [B, H, cap, D] (handed to attention as [B, cap, H, D] views, whose transpose back is
    contiguous); all rows write the same slot (streams at the same position)."""

    def __init__(self, like, rows: int, cap: int, slot: torch.Tensor):
        super().__init__()
        _, _, h, d = like.k_cache.shape
        self.bshd = _ABL["BD_LOCAL"] == "bshd"
        shape = (rows, cap, h, d) if self.bshd else (rows, h, cap, d)
        self.k_p = like.k_cache.new_zeros(*shape)
        self.v_p = like.v_cache.new_zeros(*shape)
        self.slot = slot
        self.offset = None

    def update(self, k_val, v_val, tok_idx):
        if self.bshd:
            self.k_p.index_copy_(1, self.slot, k_val)
            self.v_p.index_copy_(1, self.slot, v_val)
            return self.k_p, self.v_p
        self.k_p.index_copy_(2, self.slot, k_val.transpose(1, 2))
        self.v_p.index_copy_(2, self.slot, v_val.transpose(1, 2))
        return self.k_p.transpose(1, 2), self.v_p.transpose(1, 2)

    def load(self, r, dst, k, v):   # k, v: [n, H, D] at positions dst
        if self.bshd:
            self.k_p[r, dst] = k
            self.v_p[r, dst] = v
            return
        self.k_p[r][:, dst] = k.transpose(0, 1)
        self.v_p[r][:, dst] = v.transpose(0, 1)


class _RowCache(torch.nn.Module):
    """K [R, H, cap, D], V^T [R, H, D, cap]; rows idx_buf[:K] write slot_buf[:K]. The full caches are
    returned (as [R, cap, H, D] views); the per-row gather happens inside _sdpa_rows."""

    def __init__(self, like, rows: int, cap: int, idx_buf: torch.Tensor, slot_buf: torch.Tensor):
        super().__init__()
        _, _, h, d = like.k_cache.shape
        self.k_p = like.k_cache.new_zeros(rows, h, cap, d)
        self.vT = like.v_cache.new_zeros(rows, h, d, cap)
        self.idx_buf, self.slot_buf = idx_buf, slot_buf
        self.offset = None

    def update(self, k_val, v_val, tok_idx):
        K = k_val.shape[0]
        idx, slot = self.idx_buf[:K], self.slot_buf[:K]
        self.k_p[idx, :, slot] = k_val[:, 0]
        self.vT[idx, :, :, slot] = v_val[:, 0]
        if _ABL["BD_TRUNK_ATTN"] == "sdpa":   # rows copied out; equal batch -> plain SDPA
            return self.k_p[idx].transpose(1, 2), self.vT[idx].permute(0, 3, 1, 2).contiguous()
        return self.k_p.transpose(1, 2), self.vT.permute(0, 3, 1, 2)

    def load(self, r, dst, k, v):
        self.k_p[r][:, dst] = k.transpose(0, 1)
        self.vT[r][:, :, dst] = v.permute(1, 2, 0)


class _BSharedStack(_Stack):
    """fast_decode._Stack (same __call__ / mask) with [B]-row caches and per-row prefill loading."""

    def __init__(self, model, rows: int, max_tokens: int, device, layout: str, cap: Optional[int] = None,
                 train_window: bool = False):
        super().__init__(model, max_tokens, device, train_window, layout=layout, cap=cap)
        self.rows = rows
        _register(model)
        self.attns = _attention_modules(model)
        self.caches = [_SharedCache(_GEN_CACHES[id(a)], rows, self.cap, self.slot) for a in self.attns]
        self.n = None
        self._impl = self._call_sdpa

    def __call__(self, x, **kw):
        return self._impl(x, **kw)          # set once (no branch inside the compiled step)

    def _call_sdpa(self, x, **kw):
        return _Stack.__call__(self, x, **kw)

    def use_flash(self):
        """Transformer (BD_TRUNK_ATTN=flash): flash_attn_with_kvcache on the [B, cap, H, D] caches; every row is at
        the same position, so cache_seqlens = position + 1 for all rows."""
        assert self.layout == "compact" and self.span is None and _SharedCache_bshd()
        self.seqlens = torch.zeros(self.rows, dtype=torch.int32, device=self.slot.device)
        _FLASHKV["seqlens"], _FLASHKV["window"] = self.seqlens, (-1, -1)
        self._impl = self._call_flash

    def _call_flash(self, x, **kw):
        self.slot.copy_(self.tok_id)
        self.seqlens.copy_((self.tok_id + 1).to(torch.int32).expand(self.rows))
        out = self.model(x, tok_idx=self.tok_id, mask="flashkv", attn_impl="flashkv", **kw)
        self.tok_id.add_(1)
        return out

    def swap_in(self):
        for a, c in zip(self.attns, self.caches):
            a.kv_cache = c

    def load_row(self, r: int, n: int):
        """Copy the generator's prefilled K/V (bsz 1, positions 0..n-1) into row r."""
        assert self.n is None or self.n == n, f"streams must share the position: {self.n} vs {n}"
        dev = self.slot.device
        if self.layout == "compact":
            assert n < self.cap, f"cache too small: {n} >= {self.cap}"
            src = torch.arange(n, device=dev)
            dst = src
            if r == 0:
                self.kv_pos.copy_(torch.arange(self.cap, device=dev).unsqueeze(0))
        else:  # ring
            src = torch.arange(max(0, n - self.cap), n, device=dev)
            dst = src % self.cap
            if r == 0:
                self.kv_pos.fill_(-1)
                self.kv_pos[0, dst] = src
        for a, c in zip(self.attns, self.caches):
            g = _GEN_CACHES[id(a)]
            c.load(r, dst, g.k_cache[0, src], g.v_cache[0, src])
        self.n = n
        self.tok_id.fill_(n)


class _BRowStack:
    """Trunk: per-row patch positions, [B+1] rows (row B = scratch for bucket padding)."""

    def __init__(self, model, B: int, cap: int, device, train_window: bool = False):
        self.model, self.B, self.cap = model, B, cap
        R = B + 1
        w = getattr(model, "sliding_window", None)
        self.span = None if w is None else (w - 1 if train_window else w)
        self.ttok = torch.zeros(R, dtype=torch.long, device=device)
        self.idx_buf = None  # bound by the owner to a view of its H2D buffer
        self.slot_buf = torch.zeros(B, dtype=torch.long, device=device)
        self.kv_pos = torch.arange(cap, device=device).unsqueeze(0)
        _register(model)
        self.attns = _attention_modules(model)
        self.caches = None

    def bind(self, idx_buf):
        self.idx_buf = idx_buf
        install_row_attention()
        _PW["idx"] = idx_buf
        self.caches = [_RowCache(_GEN_CACHES[id(a)], self.B + 1, self.cap, idx_buf, self.slot_buf)
                       for a in self.attns]

    def swap_in(self):
        for a, c in zip(self.attns, self.caches):
            a.kv_cache = c

    def load_row(self, r: int, n: int):
        assert n < self.cap, f"trunk cache too small: {n} >= {self.cap}"
        src = torch.arange(n, device=self.ttok.device)
        for a, c in zip(self.attns, self.caches):
            g = _GEN_CACHES[id(a)]
            c.load(r, src, g.k_cache[0, src], g.v_cache[0, src])
        self.ttok[r] = n

    def __call__(self, x, K: int):
        idx = self.idx_buf[:K]
        t = self.ttok[idx]                                  # [K] patch position of each row
        self.slot_buf[:K].copy_(t)
        m = t.unsqueeze(1) >= self.kv_pos                   # [K, cap]
        if self.span is not None:
            m = m & ((t.unsqueeze(1) - self.span) <= self.kv_pos)
        out = self.model(x, tok_idx=t.unsqueeze(1), mask=m[:, None, None, :], attn_impl="sdpa")
        self.ttok.index_put_((idx,), t + 1)
        self.ttok[self.B].zero_()                           # scratch row never advances
        return out


# BD_TRUNK_ATTN=flash: attn_impl="flashkv" in lingua.transformer._dispatch_attention -> flash_attn_with_kvcache.
# xk / xv are the full per-row trunk caches [B, cap, H, D] returned by _AllRowsCache.update (the new key/value is
# already written at slot ttok[r]); cache_seqlens = ttok + 1 limits row r to keys 0..ttok[r].
_FLASHKV = {"seqlens": None, "window": (-1, -1)}
if _ABL["BD_TRUNK_ATTN"] == "flash":
    import lingua.transformer as _lt
    from flash_attn import flash_attn_with_kvcache as _fa_kv
    _orig_dispatch = _lt._dispatch_attention

    @torch.compiler.disable
    def _fa_call(xq, xk, xv, seqlens):     # C++ extension: graph break here (dynamo cannot trace it); the step is
        return _fa_kv(xq, xk, xv, cache_seqlens=seqlens, causal=True,  # still captured whole as a CUDA graph
                      window_size=_FLASHKV["window"])

    def _dispatch_flashkv(xq, xk, xv, mask, attn_impl):
        if attn_impl != "flashkv":
            return _orig_dispatch(xq, xk, xv, mask, attn_impl)
        return _fa_call(xq, xk, xv, _FLASHKV["seqlens"])

    _lt._dispatch_attention = _dispatch_flashkv


class _AllRowsCache(torch.nn.Module):
    """Trunk K/V in the batch-1 paper layout [B, cap, H, D]; every row writes its own slot_buf[r]."""

    def __init__(self, like, rows: int, cap: int, slot_buf: torch.Tensor):
        super().__init__()
        _, _, h, d = like.k_cache.shape
        self.k_cache = like.k_cache.new_zeros(rows, cap, h, d)
        self.v_cache = like.v_cache.new_zeros(rows, cap, h, d)
        self.rows = torch.arange(rows, device=like.k_cache.device)
        self.slot_buf = slot_buf
        self.offset = None

    def update(self, k_val, v_val, tok_idx):
        self.k_cache[self.rows, self.slot_buf] = k_val[:, 0]
        self.v_cache[self.rows, self.slot_buf] = v_val[:, 0]
        return self.k_cache, self.v_cache

    def load(self, r, dst, k, v):
        self.k_cache[r, dst] = k
        self.v_cache[r, dst] = v


class _BAllRowsStack:
    """Trunk for bucket="paper": whenever any stream closes a patch, the trunk runs on ALL B rows with the
    batch-1 paper kernels (plain scaled_dot_product_attention on per-row caches, no row gather); only rows
    that closed a patch keep the result and advance. A non-closing row writes its K/V at its next free
    slot and attends to it, but discards the output; the slot is overwritten before any kept step reads it."""

    def __init__(self, model, B: int, cap: int, device, train_window: bool = False):
        self.model, self.B, self.cap = model, B, cap
        w = getattr(model, "sliding_window", None)
        self.span = None if w is None else (w - 1 if train_window else w)
        self.ttok = torch.zeros(B, dtype=torch.long, device=device)
        self.slot_buf = torch.zeros(B, dtype=torch.long, device=device)
        self.kv_pos = torch.arange(cap, device=device).unsqueeze(0)
        self.seqlens = torch.zeros(B, dtype=torch.int32, device=device)
        _FLASHKV["seqlens"] = self.seqlens
        if _ABL["BD_TRUNK_ATTN"] == "flash":
            _FLASHKV["window"] = (-1, -1) if self.span is None else (self.span, 0)   # keys t-span..t, as the SDPA mask
            self._impl = self._call_flash
        else:
            self._impl = self._call_sdpa
        _register(model)
        self.attns = _attention_modules(model)
        self.caches = [_AllRowsCache(_GEN_CACHES[id(a)], B, cap, self.slot_buf) for a in self.attns]

    def swap_in(self):
        for a, c in zip(self.attns, self.caches):
            a.kv_cache = c

    def load_row(self, r: int, n: int):
        assert n < self.cap, f"trunk cache too small: {n} >= {self.cap}"
        src = torch.arange(n, device=self.ttok.device)
        for a, c in zip(self.attns, self.caches):
            g = _GEN_CACHES[id(a)]
            c.load(r, src, g.k_cache[0, src], g.v_cache[0, src])
        self.ttok[r] = n

    def __call__(self, x, closed):
        return self._impl(x, closed)          # chosen once in __init__ (no branch inside the compiled step)

    def _call_sdpa(self, x, closed):
        t = self.ttok
        self.slot_buf.copy_(t)
        m = t.unsqueeze(1) >= self.kv_pos                   # [B, cap]
        if self.span is not None:
            m = m & ((t.unsqueeze(1) - self.span) <= self.kv_pos)
        out = self.model(x, tok_idx=t.unsqueeze(1), mask=m[:, None, None, :], attn_impl="sdpa")
        self.ttok.add_(closed.long())
        return out

    def _call_flash(self, x, closed):        # flash_attn_with_kvcache on the per-row caches (as H-Net's released
        t = self.ttok                         # main network): row r attends to keys 0..t[r]
        self.slot_buf.copy_(t)
        self.seqlens.copy_(t + 1)
        out = self.model(x, tok_idx=t.unsqueeze(1), mask="flashkv", attn_impl="flashkv")   # mask unused by flashkv
        self.ttok.add_(closed.long())
        return out


class BatchedHier:
    """B-stream lock-step decode for a 1-level HierarchicalTransformer.

    Usage: obj = BatchedHier(gen, B, ...); obj.capture(); for each batch: obj.load(prompts, prefill_fn)
    then obj.step(bytes) per step. prefill_fn(prompt) must run the generator's bs1 prefill of one
    prompt (with the generator's own caches swapped in) and return the first sampled byte.
    """

    def __init__(self, gen, B: int, parser_factory, trunk_cap: int, compile_fns: bool = True,
                 bucket: str = "pow2", norm_head: bool = True, train_window: bool = False):
        assert len(gen.encoders) == 1, "1-level hierarchy only"
        m = gen.model
        dev = next(m.parameters()).device
        self.gen, self.model, self.B, self.dev = gen, m, B, dev
        self.norm_head, self.parser_factory, self.bucket = norm_head, parser_factory, bucket
        T = gen.max_tokens
        self.enc = _BSharedStack(m.encoders[0], B, T, dev, layout="ring", train_window=train_window)
        self.dec = _BSharedStack(m.decoders[0], B, T, dev, layout="ring", train_window=train_window)
        self.paper = bucket == "paper"
        self.trunk = (_BAllRowsStack(m.trunk, B, trunk_cap, dev, train_window) if self.paper
                      else _BRowStack(m.trunk, B, trunk_cap, dev, train_window))
        self.trans = m.transitions[0]
        self.max_pos = getattr(self.trans, "max_pos", 16)
        self.add_res = m.adding_residuals[0]
        self.freqs = m.encoders[0].rope_embeddings.freqs_cis
        de, dt = m.encoders[0].dim, m.trunk.dim
        dtype = gen.dtype
        # H2D staging: [tok (B) | boundary (B) | idx (B)]
        self.h_buf = torch.zeros(3 * B, dtype=torch.long, pin_memory=True)
        self.d_buf = torch.zeros(3 * B, dtype=torch.long, device=dev)
        self.tok = self.d_buf[:B].view(B, 1)
        self.bnd = self.d_buf[B:2 * B]
        if not self.paper:
            self.trunk.bind(self.d_buf[2 * B:3 * B])
        self.zero_idx = torch.zeros(B, 1, dtype=torch.long, device=dev)
        self.pos = torch.zeros(B, dtype=torch.long, device=dev)
        self.res = torch.zeros(B, de, dtype=dtype, device=dev)
        self.enc_out = torch.zeros(B + 1, 1, de, dtype=dtype, device=dev)
        self.trunk_out = torch.zeros(B + 1, dt, dtype=dtype, device=dev)
        self.next_tok = torch.zeros(B, 1, dtype=torch.long, device=dev)
        self.logits = torch.zeros(B, 1, m.vocab_size, dtype=dtype, device=dev)
        self.Ks = buckets(B, bucket)
        self.graphs = None
        self.compile_fns = compile_fns
        self.parsers = None

    # ---- step bodies (static, no host reads) ----
    def _encode(self):
        x = self.enc(self.model.embed_bytes(self.tok))
        self.res.copy_(x[:, 0])
        self.enc_out[: self.B].copy_(x)

    def _trunk(self, K: int):
        if self.paper:   # all rows, paper kernels; keep only the rows that closed a patch
            closed = self.bnd != 0
            xd = self.trans.down(self.enc_out[: self.B], None, self.freqs, self.zero_idx, None)
            y = self.trunk(xd, closed)
            self.trunk_out[: self.B].copy_(torch.where(closed.unsqueeze(1), y[:, 0], self.trunk_out[: self.B]))
            return
        idx = self.trunk.idx_buf[:K]
        x = self.enc_out[idx]                                               # [K, 1, de]
        xd = self.trans.down(x, None, self.freqs, self.zero_idx[:K], None)  # [K, 1, dt]
        y = self.trunk(xd, K)
        self.trunk_out.index_put_((idx,), y[:, 0])

    def _up(self, x):
        t = self.trans
        if hasattr(t, "up_norm"):
            x = t.up_norm(x)
        if not t.indexed_matmul:
            return t.trans_up(x + t.pos_encoding(self.pos.unsqueeze(1)))
        xi = t.indexed_norm(x) if hasattr(t, "indexed_norm") else x
        W = t.indexed_linear.weight                                         # [P, out, in]
        if _ABL["BD_UP"] == "paper":   # fast_decode.FastBPEByte._up, batched
            y = torch.matmul(xi, W.index_select(0, self.pos).transpose(1, 2))
        elif self.B < W.shape[0]:   # each row reads its own slice W[pos]: fused gather + reduction
            y = (W[self.pos].float() * xi.float()).sum(-1).to(xi.dtype).unsqueeze(1)   # [B, 1, out]
        else:                     # read W once: one GEMM over all P positions, then pick each row's
            ya = (xi[:, 0] @ W.reshape(-1, W.shape[-1]).t()).view(self.B, W.shape[0], W.shape[1])
            y = ya.gather(1, self.pos.view(-1, 1, 1).expand(-1, 1, W.shape[1]))
        return t.trans_up(x) + y

    def _decode(self):
        self.pos.masked_fill_(self.bnd != 0, 0)        # a row that closed a patch restarts its position
        x = self._up(self.trunk_out[: self.B].unsqueeze(1))
        if self.add_res:
            x = self.res.unsqueeze(1) + x
        y = self.dec(x)
        self.pos.add_(1).remainder_(self.max_pos)
        h = self.model.vocab_norm(y) if self.norm_head else y
        logits = self.model.vocab(h)[..., : self.model.vocab_size]
        self.logits.copy_(logits)
        self.next_tok.copy_(logits[:, -1].argmax(-1, keepdim=True))

    def capture(self):
        """Compile + capture one graph per bucket K (before any prompt is loaded; buffers are static)."""
        self.enc.swap_in(); self.dec.swap_in(); self.trunk.swap_in()
        enc = torch.compile(self._encode, dynamic=False) if self.compile_fns else self._encode
        dec = torch.compile(self._decode, dynamic=False) if self.compile_fns else self._decode
        tr = torch.compile(self._trunk, dynamic=False) if self.compile_fns else self._trunk
        self.h_buf[2 * self.B:].fill_(self.B)  # warm-up / capture rows: scratch only
        self.d_buf.copy_(self.h_buf)

        def mk(K):
            if _ABL["BD_FUSE"] == "1":   # one compiled function per bucket (as fast_decode's _GraphPair)
                if K == 0:
                    def step():
                        self._encode(); self._decode()
                else:
                    def step():
                        self._encode(); self._trunk(K); self._decode()
                return torch.compile(step, dynamic=False) if self.compile_fns else step
            if K == 0:
                return lambda: (enc(), dec())
            return lambda: (enc(), tr(K), dec())
        with torch.inference_mode():
            self.graphs = _GraphPair({K: mk(K) for K in self.Ks}, lambda: None, lambda s: None)

    # ---- state ----
    def load(self, prompts: List[List[int]], prefill_fn) -> List[int]:
        """bs1 prefill of each prompt with the generator, copied into row r. Returns first bytes."""
        assert len(prompts) == self.B
        from fast_decode import restore_generator_caches
        g = self.gen
        self.enc.n = self.dec.n = None
        firsts = []
        for r, p in enumerate(prompts):
            restore_generator_caches(self.model)
            firsts.append(prefill_fn(p))
            self.enc.load_row(r, int(g.encoders[0].current_tok_id))
            self.dec.load_row(r, int(g.decoders[0].current_tok_id))
            self.trunk.load_row(r, int(g.trunk.current_tok_id))
            self.pos[r] = g.position_cache[0].reshape(-1)[0]
            self.res[r] = g.residual_cache[0].reshape(-1, self.res.shape[1])[-1]
            self.trunk_out[r] = g.decoder_cache[-1].reshape(-1, self.trunk_out.shape[1])[-1]
        self.trunk_out[self.B].zero_()
        self.enc.swap_in(); self.dec.swap_in(); self.trunk.swap_in()
        self.parsers = []
        for p in prompts:
            q = self.parser_factory()
            q.prime(p)
            self.parsers.append(q)
        torch.cuda.synchronize()
        return firsts

    # ---- public ----
    def step(self, bytes_in: List[int], stats: Optional[dict] = None) -> List[int]:
        """Advance every stream by one byte (bytes_in[r] is stream r's input). Returns the B argmaxes."""
        import time
        B = self.B
        t0 = time.perf_counter()
        bnd = [q.feed(b) for q, b in zip(self.parsers, bytes_in)]
        t1 = time.perf_counter()
        idx = [r for r in range(B) if bnd[r]]
        k = len(idx)
        K = 0 if k == 0 else next(x for x in self.Ks if x >= k)
        h = self.h_buf
        h[:B] = torch.tensor(bytes_in, dtype=torch.long)
        h[B:2 * B] = torch.tensor(bnd, dtype=torch.long)
        if k:
            h[2 * B:2 * B + k] = torch.tensor(idx, dtype=torch.long)
        h[2 * B + k:] = B
        self.d_buf.copy_(h, non_blocking=True)
        self.graphs(K)
        out = self.next_tok.view(-1).tolist()
        self.last_boundary = bnd
        if stats is not None:
            stats["parse_ms"] = (t1 - t0) * 1e3
            stats["k"], stats["K"] = k, K
        return out


class BatchedLlama:
    """B-stream lock-step decode for apps/main LMTransformer (prompts trimmed to equal token length)."""

    def __init__(self, gen, B: int, cap: int, compile_fns: bool = True):
        m = gen.model
        dev = next(m.parameters()).device
        self.gen, self.model, self.B = gen, m, B
        self.lm = _BSharedStack(m, B, gen.max_tokens, dev, layout="compact", cap=cap)
        self.lm.window = None   # as in fast_decode.FastLlama (no window at decode)
        self.lm.span = None
        if _ABL["BD_TRUNK_ATTN"] == "flash":
            self.lm.use_flash()
        self.h_buf = torch.zeros(B, dtype=torch.long, pin_memory=True)
        self.d_buf = torch.zeros(B, dtype=torch.long, device=dev)
        self.tok = self.d_buf.view(B, 1)
        self.next_tok = torch.zeros(B, 1, dtype=torch.long, device=dev)
        self.logits = torch.zeros(B, 1, m.output.weight.shape[0], dtype=gen.dtype, device=dev)
        self.compile_fns = compile_fns
        self.graphs = None

    def _step(self):
        logits = self.lm(self.tok)
        self.logits.copy_(logits)
        self.next_tok.copy_(logits[:, -1].argmax(-1, keepdim=True))

    def capture(self):
        self.lm.swap_in()
        f = torch.compile(self._step, dynamic=False) if self.compile_fns else self._step
        with torch.inference_mode():
            self.graphs = _GraphPair({"tok": f}, lambda: None, lambda s: None)

    def load(self, prompts: List[List[int]], prefill_fn) -> List[int]:
        from fast_decode import restore_generator_caches
        self.lm.n = None
        firsts = []
        for r, p in enumerate(prompts):
            restore_generator_caches(self.model)
            firsts.append(prefill_fn(p))
            self.lm.load_row(r, int(self.gen.current_tok_id))
        self.lm.swap_in()
        torch.cuda.synchronize()
        return firsts

    def step(self, toks_in: List[int], stats: Optional[dict] = None) -> List[int]:
        self.h_buf[:] = torch.tensor(toks_in, dtype=torch.long)
        self.d_buf.copy_(self.h_buf, non_blocking=True)
        self.graphs("tok")
        if stats is not None:
            stats["parse_ms"], stats["k"], stats["K"] = 0.0, 0, 0
        return self.next_tok.view(-1).tolist()
