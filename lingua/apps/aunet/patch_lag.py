# Patch-lag machinery for the 2-stage AU-Net hierarchy.
#
# The global (trunk) vector a byte reads is pooled at the FIRST byte of its patch
# (`SimpleTransition.down` gathers `h_enc[start_j]`), so a byte at offset r inside its patch reads
# a vector that is r bytes STALE -- it has never seen the bytes of the word being written.  This
# module provides
#
#   * `split_forward`   -- the hierarchical forward taken apart so a caller can substitute the
#                          per-patch global vectors between the trunk and the up-projection,
#   * `teacher_globals` -- the exact "Scratchpad" oracle: the trunk output patch j WOULD have had
#                          if its vector had been pooled at byte `start_j + r` instead of at
#                          `start_j`, computed for every patch at once via a prefix-KV pass,
#   * `PatchLagUpdater` -- the lightweight residual updater that is trained to approximate it.
#
# Everything here is 2-stage only (one encoder / one transition / one decoder), which is what the
# 1.3B `aunet2` checkpoints are; `split_forward` asserts it.
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from lingua.transformer import apply_rotary_emb
from apps.main.transformer import cross_entropy  # noqa: F401  (re-exported for probe scripts)


# --------------------------------------------------------------------------------------------
# 1. the forward, taken apart
#
# None of these disable grad: the eval scripts switch it off globally, while offset-aware
# PRETRAINING needs the encoder, both trunk passes and the decoder all differentiable.
# --------------------------------------------------------------------------------------------
@dataclass
class Feats:
    """Everything the byte->patch->byte plumbing needs, computed once per batch."""
    ids: torch.Tensor           # [B, T]   input bytes (BOS + text, zero-padded)
    mask: torch.Tensor          # [B, T]   bool, True at patch-start bytes
    res: torch.Tensor           # [B, T, d_local]  encoder output (the local residual)
    patch_in: torch.Tensor      # [B, P, d_glob]   trunk INPUT  (pooled at each patch start)
    glob: torch.Tensor          # [B, P, d_glob]   trunk OUTPUT (the standard global vectors)
    idx: torch.Tensor           # [B, P]   byte index each patch slot was pooled at
    repeat_idx: torch.Tensor    # [B, T]   patch slot each byte reads
    patch_offset: torch.Tensor  # [B, T]   byte's offset inside its own patch (= t - patch start).
    #                                       0 only at a patch-start byte, where the global vector
    #                                       was pooled at this very byte; >= 1 means the vector
    #                                       predates that many bytes of the current word.
    n_patches: torch.Tensor     # [B]      number of real patches per row
    cache: list                 # per trunk layer, the standard stream's (k, v) after RoPE
    freq_cis: torch.Tensor      # trunk RoPE table
    p_eff: int                  # only the first p_eff patch slots are ever read


def split_forward(model, ids, level_mask, attn_impl: str = "fmha") -> Feats:
    """Run embed -> encoder -> down -> trunk and return the pieces (trunk in sdpa, see note)."""
    assert len(model.encoders) == 1, "patch_lag is 2-stage only"
    trans, enc = model.transitions[0], model.encoders[0]

    x = model.embed_bytes(ids)
    masks, _, _ = model.get_pool_mask(
        level_mask,
        [e.max_seqlen for e in model.encoders] + [model.trunk.max_seqlen],
        return_idcs=False,
        force_first=True,
    )
    mask = masks[0]
    res = enc(x, attn_impl=attn_impl)
    patch_in = trans.down(res, mask, enc.rope_embeddings.freqs_cis)   # also sets trans.idx
    idx = trans.idx

    glob, cache, freq_cis = trunk_cached(model.trunk, patch_in)

    S = min(trans.seqlen_in, mask.shape[1])
    repeat_idx = mask[:, :S].cumsum(1)
    repeat_idx = repeat_idx - repeat_idx[:, 0].clone().unsqueeze(-1)
    # arange(T), not trans.position: that buffer is a fixed arange(seqlen_in=8192), so using it
    # directly would forbid any shorter sequence (the MC scorers pad to a few hundred bytes).
    patch_offset = (torch.arange(repeat_idx.shape[1], device=repeat_idx.device)
             - idx.gather(1, repeat_idx))                             # NOT mod max_pos
    n_patches = mask[:, :S].sum(1).clamp(min=1)
    return Feats(ids=ids, mask=mask, res=res, patch_in=patch_in, glob=glob, idx=idx,
                 repeat_idx=repeat_idx, patch_offset=patch_offset, n_patches=n_patches,
                 cache=cache, freq_cis=freq_cis, p_eff=int(n_patches.max().item()))


def decode_from_globals(model, f: Feats, glob: torch.Tensor,
                        position: Optional[torch.Tensor] = None,
                        repeat_idx: Optional[torch.Tensor] = None,
                        local_delta: Optional[torch.Tensor] = None,
                        attn_impl: str = "fmha") -> torch.Tensor:
    """up-project `glob`, run the local decoder, return next-byte logits [B, T, V].

    `position`   overrides the `IndexedMatMul` offset index (default: real staleness % max_pos).
    `repeat_idx` overrides which patch slot each byte reads (default: its own patch).
    `local_delta` [B,T,d_local] is added AFTER the up-projection, i.e. in the same space and at
    the same point as the up-projected patch vector meets the byte residual (inject="local").
    """
    trans, dec = model.transitions[0], model.decoders[0]
    if repeat_idx is None:
        repeat_idx = f.repeat_idx
    x = trans.up_norm(glob)
    x = x.gather(1, repeat_idx.unsqueeze(-1).expand(-1, -1, trans.dim_out))
    if position is None:
        position = f.patch_offset % trans.max_pos
    x = trans.trans_up(x) + trans.indexed_linear(x, position)
    if local_delta is not None:
        x = x + local_delta
    if model.adding_residuals[0]:
        x = f.res + x
    x = dec(x, attn_impl=attn_impl)
    logits = model.vocab(model.vocab_norm(x))
    if model.n_future > 1:
        logits = logits.unflatten(-1, (model.n_future, model.vocab_size))[..., 0, :]
    return logits


# --------------------------------------------------------------------------------------------
# 2. the trunk, with a KV cache, and the partial-patch (oracle / teacher) pass
# --------------------------------------------------------------------------------------------
# NOTE on attention implementation.  The trunk of the 1.3B aunet2 checkpoint has
# sliding_window=4096 > max_seqlen=3200, i.e. its mask is plain causal, so running it under sdpa
# is exactly the fmha computation up to floating-point noise.  The local encoder/decoder keep
# fmha, where the 512-byte window matters.  `patch_lag_oracle.py` reports the full-mode
# fmha-vs-sdpa BPB difference as a sanity number.
def _qkv(layer, h, freq_cis):
    att = layer.attention
    B, P, _ = h.shape
    H, D = att.n_heads, att.head_dim
    xn = layer.attention_norm(h)
    q = att.wq(xn).view(B, P, H, D)
    k = att.wk(xn).view(B, P, att.n_kv_heads, D)
    v = att.wv(xn).view(B, P, att.n_kv_heads, D)
    q, k = apply_rotary_emb(q, k, 1, freq_cis[0:P])
    return att, q, k, v


def _ffn(layer, h, attn_out):
    h = h + attn_out
    return h + layer.feed_forward(layer.ffn_norm(h))


def freqs_at(trunk, positions: torch.Tensor) -> torch.Tensor:
    """The trunk's RoPE table evaluated at arbitrary, possibly FRACTIONAL positions.

    `precompute_freqs_cis` builds the same thing at t = arange(end); the frequencies are smooth in
    t, so nothing stops us asking for t = 0, 0.5, 1, 1.5, ...  That is what lets an accumulation
    variant add entries WITHOUT moving the ones already there.
    """
    rope = trunk.rope_embeddings
    d = rope.head_dim
    freqs = 1.0 / (rope.theta ** (torch.arange(0, d, 2, device=positions.device)[: d // 2].float() / d))
    f = torch.outer(positions.float(), freqs)
    cos, sin = f.cos(), f.sin()
    return torch.stack((cos, -sin, sin, cos), dim=-1).view(*f.size(), 2, 2)


def trunk_cached(trunk, patch_in, freq_cis=None):
    """Standard causal trunk forward; also returns the per-layer (k, v) so a partial-patch stream
    can attend to the STANDARD patches without recomputing them."""
    if freq_cis is None:
        freq_cis = trunk.rope_embeddings(seqlen=trunk.max_seqlen, tok_idx=None)
    h = patch_in
    cache = []
    for layer in trunk.layers:
        att, q, k, v = _qkv(layer, h, freq_cis)
        cache.append((k, v))
        o = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
        )
        B, P = h.shape[0], h.shape[1]
        h = _ffn(layer, h, att.wo(o.transpose(1, 2).reshape(B, P, att.n_heads * att.head_dim)))
    return h, cache, freq_cis


def trunk_partial(trunk, patch_alt, cache, freq_cis, append: bool = False,
                  freq_cis_q=None):
    """Trunk output for a stream where slot j carries a DIFFERENT vector for patch j.

    Slot j attends to the cached STANDARD patches at positions < j plus its own key/value -- i.e.
    exactly the context a Scratchpad forward would see when the current patch is still open.  The
    partial slots never see each other, so all patches can be processed in one pass.
    """
    B, P, _ = patch_alt.shape
    h = patch_alt
    causal = torch.ones(P, P, dtype=torch.bool, device=h.device).tril(0 if append else -1)
    for layer, (k_std, v_std) in zip(trunk.layers, cache):
        att, q, k, v = _qkv(layer, h, freq_cis_q if freq_cis_q is not None else freq_cis)
        H, D = att.n_heads, att.head_dim
        scale = D ** -0.5
        qh = q.transpose(1, 2)                                    # [B,H,P,D]
        s_prev = torch.matmul(qh, k_std.transpose(1, 2).transpose(-1, -2)) * scale
        s_prev = s_prev.masked_fill(~causal, float("-inf"))
        s_self = (qh * k.transpose(1, 2)).sum(-1, keepdim=True) * scale
        w = torch.softmax(torch.cat([s_prev, s_self], dim=-1).float(), dim=-1).to(qh.dtype)
        o = torch.matmul(w[..., :P], v_std.transpose(1, 2)) + w[..., P:] * v.transpose(1, 2)
        h = _ffn(layer, h, att.wo(o.transpose(1, 2).reshape(B, P, H * D)))
    return h


def pool_at_offset(model, f: Feats, r: int) -> torch.Tensor:
    """`p_j` re-pooled at byte `start_j + r` instead of `start_j` -> [B, P, d_glob].

    Slots whose patch is shorter than r are meaningless, but they are never read: only bytes at
    staleness exactly r use offset r, and such a byte exists only if its patch is longer than r.
    """
    trans = model.transitions[0]
    T = f.res.shape[1]
    idx = (f.idx + r).clamp(max=T - 1)
    x = f.res.gather(1, idx.unsqueeze(-1).expand(-1, -1, trans.dim_in))
    return trans.trans_down(trans.down_norm(x))


def teacher_globals_full(model, f: Feats, r: int) -> torch.Tensor:
    """The same re-pooling, but run through the trunk as ONE ORDINARY FORWARD.

    Differs from `teacher_globals` in exactly one way: here every patch slot carries its
    offset-r vector, so the partial vectors also attend to EACH OTHER.  `teacher_globals` keeps
    the prefix at its real (word-start) vectors and lets only slot j be partial, which is what a
    Scratchpad decoder actually sees.  This variant is the "what if the whole global sequence were
    re-pooled mid-word" counterfactual, and it is also the check that the prefix-KV shortcut is
    not itself the cause of the Stage -1 result -- no custom attention is involved here at all.
    """
    P = f.p_eff                       # slots past the last real patch are never read (causal)
    out, _, _ = trunk_cached(model.trunk, pool_at_offset(model, f, r)[:, :P])
    return torch.cat([out, f.glob[:, P:]], dim=1)


def teacher_globals(model, f: Feats, r: int, append: bool = False,
                    shift: float = 0.0) -> torch.Tensor:
    """The oracle global vectors for read-staleness r (= Scratchpad's extra forward).

    Only the first `f.p_eff` slots are computed: a byte never reads a slot beyond the last real
    patch, and the partial slots never attend to each other, so the tail is exactly dead weight.
    The tail is filled with the standard vectors so the tensor can be gathered as usual.
    """
    P = f.p_eff
    alt = pool_at_offset(model, f, r)[:, :P]
    cache = [(k[:, :P], v[:, :P]) for k, v in f.cache]
    fq = None
    if shift:
        fq = freqs_at(model.trunk,
                      torch.arange(P, device=alt.device, dtype=torch.float32) + shift
                      ).to(f.glob.dtype)
    out = trunk_partial(model.trunk, alt, cache, f.freq_cis, append=append, freq_cis_q=fq)
    return torch.cat([out, f.glob[:, P:]], dim=1)


# --------------------------------------------------------------------------------------------
# 3. the lightweight residual updater (Stage 1+)
# --------------------------------------------------------------------------------------------
class PatchLagUpdater(nn.Module):
    """The update  m * alpha * delta,  with  m selected by `act` (default: patch_offset >= 1).

    Where the update lands is the caller's choice (`--inject`):
      global : added to the patch vector BEFORE up_norm        -> out_dim = d_glob (2048)
      local  : added AFTER the up-projection, beside the byte residual -> out_dim = d_local (512)
    The local point is the more natural one -- it edits the embedding of a non-boundary BYTE
    rather than the identity of the patch, which Stage -1 showed the model is very sensitive to.

    Everything is computed from the FROZEN local hidden states of the current patch (bytes
    [t - patch_offset_t, t]) -- causal by construction -- and is a no-op at initialisation
    (`proj` is zero-init, the gate starts at sigmoid(-3) ~ 0.047), so training can only move away
    from the unmodified model, never start off it.

    kind="linear" : delta = W [LN(mean); LN(last)]                      (pooling, order-blind)
    kind="attn"   : one causal attention layer over the last `ctx` bytes, masked to the current
                    patch -- the intra-patch order model.  (Linear attention with a per-patch
                    state reset is not available in this repo: `fla`'s chunk kernels cannot reset
                    mid-chunk.  A hard 16-byte window is exact here, since the IndexedMatMul
                    offset index itself wraps at 16.)
    """

    def __init__(self, d_local: int, d_glob: int, kind: str = "linear",
                 summary: str = "mean_last", gate: str = "scalar", scope: str = "patch",
                 use_gread: bool = False, use_offset: bool = False, d_offset: int = 32,
                 ctx: int = 16, d_head: int = 256, hidden: int = 0, depth: int = 1,
                 extra_dim: int = 0, out_dim: Optional[int] = None, norm_eps: float = 1e-5,
                 act: str = "lag"):
        super().__init__()
        assert kind in ("linear", "attn", "gread")
        assert summary in ("last", "mean", "mean_last")
        assert gate in ("fixed", "scalar", "input", "vector")
        assert scope in ("patch", "prefix")
        assert act in ("lag", "start", "all")
        self.kind, self.summary, self.gate_kind = kind, summary, gate
        self.scope, self.use_gread, self.ctx = scope, use_gread, ctx
        # WHERE the head is allowed to act.  "lag" is the patch-lag head this class was written
        # for.  "start" points the same parameters at patch_offset == 0 instead -- the byte that
        # has just seen the first byte of a new root and must predict the second.  That position
        # is 21.8% of bytes but 49.3% of the held-out loss (BPB 3.06 vs 0.82 elsewhere), and no
        # patch-lag mechanism can reach it, because the vector it reads is already fresh.  With
        # identical parameters, inputs and dense compute, "start" vs "lag" isolates WHERE the
        # capacity should be spent from HOW MUCH of it there is.
        self.act = act
        # patch_offset as an explicit INPUT, not only as the mask / attention window.  The frozen
        # model already conditions on it through IndexedMatMul, but the head cannot see it at all
        # unless it is handed over -- and "how far into the word am I" plausibly changes how the
        # same bytes should be summarised.  Bucketed at max_pos (16), which is where the frozen
        # offset index itself saturates.
        self.use_offset, self.n_offset = use_offset, ctx + 1
        if use_offset:
            self.offset_emb = nn.Embedding(self.n_offset, d_offset)
            nn.init.normal_(self.offset_emb.weight, std=0.02)

        if kind == "gread":
            # CONTROL: the delta may depend only on the patch vector the model ALREADY reads --
            # same parameter budget, zero new information.  Whatever this recovers is generic
            # extra capacity in the up-path, not a patch-lag fix.
            d_in = 0
            use_gread = True
            self.use_gread = True
        elif kind == "linear":
            d_in = d_local * (2 if summary == "mean_last" else 1)
        else:
            self.q = nn.Linear(d_local, d_head, bias=False)
            self.k = nn.Linear(d_local, d_head, bias=False)
            self.v = nn.Linear(d_local, d_head, bias=False)
            self.in_norm = nn.LayerNorm(d_local, eps=norm_eps)
            self.d_head = d_head
            d_in = d_head
        d_in += (d_glob if use_gread else 0) + (d_offset if use_offset else 0) + extra_dim
        self.d_in = d_in
        self.out_dim = out_dim or d_glob
        self.norm = nn.LayerNorm(d_in, eps=norm_eps)
        # `hidden` is purely a CAPACITY knob for the params sweep: 0 keeps the single projection,
        # h > 0 inserts one GELU layer so the parameter count can be swept over ~64x at a fixed
        # feature set.  Only the OUTPUT layer is zero-init, so step 0 is a no-op either way.
        self.hidden, self.depth = hidden, depth
        if hidden:
            layers = [nn.Linear(d_in, hidden, bias=False), nn.GELU()]
            for _ in range(max(0, depth - 1)):
                layers += [nn.Linear(hidden, hidden, bias=False), nn.GELU()]
            layers.append(nn.Linear(hidden, self.out_dim, bias=False))
            self.proj = nn.Sequential(*layers)
            nn.init.zeros_(self.proj[-1].weight)
        else:
            self.proj = nn.Linear(d_in, self.out_dim, bias=False)
            nn.init.zeros_(self.proj.weight)
        if gate == "scalar":
            self.gate_logit = nn.Parameter(torch.tensor([-3.0]))
        elif gate in ("input", "vector"):
            self.gate_lin = nn.Linear(d_in, 1 if gate == "input" else self.out_dim)
            nn.init.zeros_(self.gate_lin.weight)
            nn.init.constant_(self.gate_lin.bias, -3.0)

    # -- feature builders ---------------------------------------------------------------------
    def _pooled(self, res, patch_offset):
        B, T, _ = res.shape
        if self.summary == "last":
            return res
        c = res.float().cumsum(1)
        if self.scope == "patch":
            start = (torch.arange(T, device=res.device)[None, :] - patch_offset).clamp(min=0)
            prev = (start - 1).clamp(min=0)
            before = torch.where((start > 0).unsqueeze(-1),
                                 c.gather(1, prev.unsqueeze(-1).expand_as(c)),
                                 torch.zeros_like(c))
            cnt = (patch_offset + 1).clamp(min=1).unsqueeze(-1)
        else:
            before = torch.zeros_like(c)
            cnt = torch.arange(1, T + 1, device=res.device)[None, :, None]
        mean = ((c - before) / cnt).to(res.dtype)
        return mean if self.summary == "mean" else torch.cat([mean, res], dim=-1)

    def _attn(self, res, patch_offset):
        B, T, D = res.shape
        L = self.ctx
        x = self.in_norm(res)
        pad = F.pad(x, (0, 0, L - 1, 0))                       # left-pad with zeros
        ctx = pad.unfold(1, L, 1).permute(0, 1, 3, 2)          # [B,T,L,D], slot s = byte t-(L-1)+s
        q = self.q(x)                                          # [B,T,dh]
        k = self.k(ctx); v = self.v(ctx)                       # [B,T,L,dh]
        if self.act == "lag":
            reach = patch_offset.clamp(max=L - 1)                   # same-patch (and causal)
        else:
            # at a patch start the current patch is one byte long, so a same-patch window would
            # hand the head nothing but res[t] itself.  Give it the plain causal window: the
            # bytes of the PREVIOUS root are what a boundary prediction actually leans on.
            reach = torch.arange(T, device=res.device)[None, :].expand(B, T).clamp(max=L - 1)
        keep = (torch.arange(L, device=res.device)[None, None, :]
                >= (L - 1 - reach).unsqueeze(-1))
        sc = (k * q.unsqueeze(2)).sum(-1) * (self.d_head ** -0.5)
        sc = sc.masked_fill(~keep, float("-inf"))
        w = torch.softmax(sc.float(), dim=-1).to(v.dtype)
        return (w.unsqueeze(-1) * v).sum(2)

    def init_weights(self, init_std=None, factor=1.0):
        """Re-apply the constructor's initialisation.

        lingua builds the model on the meta device and materialises it with `init_weights()`, so
        whatever __init__ wrote is thrown away; a module that does not implement this ends up all
        zeros -- including the LayerNorm gains, which silences the head completely.
        """
        std = init_std or (self.d_in ** -0.5)
        for m in self.modules():
            if isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
        if self.kind == "attn":
            for lin in (self.q, self.k, self.v):
                nn.init.trunc_normal_(lin.weight, std=std, a=-3 * std, b=3 * std)
        if self.use_offset:
            nn.init.normal_(self.offset_emb.weight, std=0.02)
        if isinstance(self.proj, nn.Sequential):
            for m in self.proj[:-1]:
                if isinstance(m, nn.Linear):
                    sd = m.in_features ** -0.5
                    nn.init.trunc_normal_(m.weight, std=sd, a=-3 * sd, b=3 * sd)
            nn.init.zeros_(self.proj[-1].weight)          # zero-init OUTPUT -> step 0 is a no-op
        else:
            nn.init.zeros_(self.proj.weight)
        if self.gate_kind == "scalar":
            with torch.no_grad():
                self.gate_logit.fill_(-3.0)
        elif self.gate_kind in ("input", "vector"):
            nn.init.zeros_(self.gate_lin.weight); nn.init.constant_(self.gate_lin.bias, -3.0)

    def reset_parameters(self, init_std=None, factor=1.0):
        self.init_weights(init_std, factor)

    # -- 1. FEATURES: what the head is allowed to see -----------------------------------------
    #    This is the ONLY thing that differs between the variants; everything below is shared.
    def features(self, g_read, res, patch_offset, extra=None):
        """-> s [B, T, d_in]. Causal by construction: only bytes in [patch start .. t]."""
        parts = []
        if self.kind == "gread":
            pass                                   # control: no local bytes at all
        elif self.kind == "linear":
            parts.append(self._pooled(res, patch_offset))      # mean / last over the current patch
        else:
            parts.append(self._attn(res, patch_offset))        # order-aware over the current patch
        if self.use_gread:
            parts.append(g_read)                   # the patch vector the model already reads
        if self.use_offset:                        # how far into the word this byte is
            parts.append(self.offset_emb(patch_offset.clamp(max=self.n_offset - 1)))
        if extra is not None:
            parts.append(extra)                    # positive control only (see --cheat)
        if not parts:
            parts = [g_read]
        return torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]

    # -- 2. DIRECTION: where to move the representation ----------------------------------------
    def direction(self, s):
        """-> delta [B, T, out_dim]. Zero-init, so this is exactly 0 at step 0."""
        return self.proj(s)

    # -- 3. STEP SIZE: how far to move -----------------------------------------------------------
    def step_size(self, s):
        """-> alpha, scalar or [B, T, 1] / [B, T, out_dim]. Starts at sigmoid(-3) ~ 0.047."""
        if self.gate_kind == "fixed":
            return torch.ones((), device=s.device, dtype=s.dtype)
        if self.gate_kind == "scalar":
            return torch.sigmoid(self.gate_logit).to(s.dtype)
        return torch.sigmoid(self.gate_lin(s)).to(s.dtype)

    # -- 4. SCOPE: where it is allowed to act ----------------------------------------------------
    def scope_mask(self, patch_offset, dtype):
        """1 where the head may act; 0 elsewhere, so the rest of the model is untouched."""
        if self.act == "all":
            return torch.ones_like(patch_offset, dtype=dtype).unsqueeze(-1)
        cond = (patch_offset == 0) if self.act == "start" else (patch_offset >= 1)
        return cond.unsqueeze(-1).to(dtype)

    def forward(self, g_read, res, patch_offset, extra=None):
        s = self.norm(self.features(g_read, res, patch_offset, extra))
        delta = self.direction(s)
        alpha = self.step_size(s)
        m = self.scope_mask(patch_offset, delta.dtype)
        return m * (alpha * delta), alpha


# --------------------------------------------------------------------------------------------
# 4. offset-aware pretraining (plan Sec 16 -- the one route the frozen setting cannot test)
# --------------------------------------------------------------------------------------------
@torch.no_grad()
def sample_patch_offsets(f: Feats, gen=None) -> torch.Tensor:
    """r_j ~ U{0 .. len_j - 1} per patch -> [B, P]. len_j from consecutive pool positions."""
    idx = f.idx
    nxt = torch.cat([idx[:, 1:], idx[:, -1:] + 1], dim=1)
    length = (nxt - idx).clamp(min=1)
    r = (torch.rand(idx.shape, device=idx.device, generator=gen) * length).long()
    return r.clamp(min=0).minimum(length - 1)


def offset_aware_globals(model, f: Feats, r: torch.Tensor):
    """Per-byte global vectors where patch j is re-pooled at `start_j + r_j`.

    CAUSALITY -- the whole point.  A byte may only read the re-pooled vector if it sits AT or
    AFTER the position that vector was pooled at; bytes earlier in the patch keep the ordinary
    start-pooled vector.  Without that split the re-pooled vector would hand the first bytes of a
    patch the bytes that come later in it, and the model would learn to read the future.

      byte offset <  r_j : ordinary vector, pooled at start_j          (unchanged)
      byte offset >= r_j : vector pooled at start_j + r_j <= t         (fresh, still causal)

    One extra trunk pass (prefix-KV, so the earlier patches stay at their real vectors, which is
    what a Scratchpad decoder actually sees).  Sampling r PER PATCH covers every offset in that
    single pass, so the step costs ~1 extra trunk forward rather than one per offset.
    """
    trans = model.transitions[0]
    T = f.res.shape[1]
    idx_alt = (f.idx + r).clamp(max=T - 1)
    x = f.res.gather(1, idx_alt.unsqueeze(-1).expand(-1, -1, trans.dim_in))
    p_alt = trans.trans_down(trans.down_norm(x))

    P = f.p_eff
    cache = [(k[:, :P], v[:, :P]) for k, v in f.cache]
    g_alt = trunk_partial(model.trunk, p_alt[:, :P], cache, f.freq_cis)
    g_alt = torch.cat([g_alt, f.glob[:, P:]], dim=1)

    exp = lambda g: g.gather(1, f.repeat_idx.unsqueeze(-1).expand(-1, -1, g.shape[-1]))
    fresh_ok = (f.patch_offset >= r.gather(1, f.repeat_idx)).unsqueeze(-1)
    return torch.where(fresh_ok, exp(g_alt), exp(f.glob))


# --------------------------------------------------------------------------------------------
# 5. accumulation: extra global slots at the bytes right after each boundary
# --------------------------------------------------------------------------------------------
def accumulate_globals(model, f: Feats, k: int, dup: bool = False, pos: str = "table"):
    """Give the trunk k EXTRA slots per patch, pooled at the k bytes following the boundary.

    Every intervention tested so far REPLACES the vector a byte reads.  This one ADDS: patch j
    contributes slots pooled at start_j, start_j+1, ... start_j+k (clamped inside the patch), and
    a byte reads the most recent slot whose pool position is <= its own index.  The global path
    therefore refreshes k+1 times per patch instead of once, and the earlier slots stay exactly
    where they were.

    Causal by construction (a byte only ever reads a slot pooled at or before itself) and
    k=0 reproduces the ordinary forward exactly, which is the machinery's own test.

    Cost: the trunk runs on (k+1) x as many slots, so attention is (k+1)^2 x.  Note this also
    shifts every patch's RoPE position (patch j moves from slot j to slot j*(k+1)) -- inherent to
    changing the global sampling rate, and part of what a frozen trunk has to absorb.

    `dup=True` is the control that separates those two things: the sequence is lengthened exactly
    the same way and every RoPE position moves exactly the same way, but the extra slots are
    DUPLICATES of the boundary vector, carrying no new bytes.  Whatever `dup` costs is structural;
    only the gap between `acc` and `dup` is about the added information.

    `pos` selects the RoPE positions, and separates one more thing.
      "table" : consecutive 0..S-1 from the model's own precomputed table (the default)
      "int"   : consecutive 0..S-1, but built by `freqs_at` -- same positions as "table" through
                a different code path, so comparing the two isolates the numerical path from the
                positions (the model's table was built on CPU in fp32 then cast to bf16; ours is
                built on GPU, and trig at t ~ 3000 rad diverges in the last few digits)
      "frac"  : j + o/(k+1)
      "same"  : j for every o -- all copies of a patch share one position.  With dup=True that
                makes the duplicated keys/values genuinely identical, and duplicating every entry
                of a sequence with identical scores leaves the attention output unchanged, so
                this must be an exact no-op.  It is the test that accdup's cost is ALL RoPE.  By default the lengthened sequence is given
    consecutive RoPE positions, so patch j moves from position j to j*(k+1) -- every patch the
    trunk ever learned about is now somewhere else.  With frac_pos the entry pooled at
    patch_offset o sits at position j + o/(k+1), so the ORIGINAL entries keep exactly the integer
    positions they had and only the new ones land in between.  Comparing the two isolates the
    RoPE shift from everything else about adding entries.
    """
    trans = model.transitions[0]
    T = f.res.shape[1]
    P = f.p_eff
    # the extended sequence must still fit the trunk's RoPE table; windows with short patches can
    # carry ~1265 patches, so k=2 (3795 slots) already overflows a 3200-slot trunk.
    if P * (k + 1) > model.trunk.max_seqlen:
        raise ValueError(f"acc k={k} needs {P * (k + 1)} trunk slots > "
                         f"max_seqlen {model.trunk.max_seqlen} (p_eff={P})")
    idx = f.idx[:, :P]
    keep = torch.arange(P, device=idx.device).unsqueeze(0) < f.n_patches.unsqueeze(1)
    idx = torch.where(keep, idx, torch.full_like(idx, T - 1))      # keep q monotone
    nxt = torch.cat([idx[:, 1:], torch.full_like(idx[:, :1], T)], dim=1)
    offs = torch.zeros(k + 1, dtype=torch.long, device=idx.device) if dup \
        else torch.arange(k + 1, device=idx.device)
    q = (idx.unsqueeze(-1) + offs).minimum((nxt - 1).unsqueeze(-1)).clamp(max=T - 1)
    q = q.flatten(1).contiguous()                                  # [B, P*(k+1)], non-decreasing

    x = f.res.gather(1, q.unsqueeze(-1).expand(-1, -1, trans.dim_in))
    fc = None
    if pos in ("frac", "int", "same"):
        base = torch.arange(P, device=q.device, dtype=torch.float32).unsqueeze(-1)
        off = torch.arange(k + 1, device=q.device, dtype=torch.float32)
        t = {"frac": base + off / (k + 1),
             "int":  base * (k + 1) + off,
             "same": base + off * 0}[pos]
        fc = freqs_at(model.trunk, t.flatten()).to(f.glob.dtype)
    g_acc, _, _ = trunk_cached(model.trunk, trans.trans_down(trans.down_norm(x)), freq_cis=fc)

    pos = torch.arange(T, device=q.device).unsqueeze(0).expand(q.shape[0], -1).contiguous()
    slot = (torch.searchsorted(q, pos, right=True) - 1).clamp(min=0)
    g_byte = g_acc.gather(1, slot.unsqueeze(-1).expand(-1, -1, g_acc.shape[-1]))
    offset = (pos - q.gather(1, slot)).clamp(min=0)                # bytes since the slot was pooled
    return g_byte, offset


@torch.no_grad()
def refresh_globals(model, f: Feats, k: int, append: bool = False, shift: float = 0.0):
    """TRANSIENT refresh: re-pool patch j at start_j + k, but keep the sequence one entry per patch.

    The difference from `accumulate_globals` is what the rest of the sequence sees.  There the
    extra entry joins the trunk sequence, so it takes a RoPE position and every later patch
    attends to it -- it becomes a permanent member.  Here the re-pooled vector is computed against
    the ordinary prefix (prefix-KV) and is read only by the bytes of its own patch; nothing
    attends to it and no position moves.  The canonical global sequence stays exactly as trained.

      byte patch_offset <  k : ordinary vector (pooled at start_j)
      byte patch_offset >= k : vector pooled at start_j + k <= t   (causal)
    """
    g_fresh = teacher_globals(model, f, k, append=append, shift=shift)
    exp = lambda g: g.gather(1, f.repeat_idx.unsqueeze(-1).expand(-1, -1, g.shape[-1]))
    return torch.where((f.patch_offset >= k).unsqueeze(-1), exp(g_fresh), exp(f.glob))
