"""Non-boundary transformer `T_N` (brainstorming/bpebyte_boundary_nonboundary_experiment.md).

The hierarchy computes ONE global vector per patch, pooled at the patch's first byte, and every
byte of that patch reads it.  A byte at offset `r` inside its patch therefore reads a vector that
has not seen the `r` bytes it has just been handed -- the *patch lag*.

`T_N` is a small byte-level transformer that runs ONLY inside the current patch and refreshes the
global read at non-boundary positions:

    q_{i,j} = e_{i,j} + boundary_proj(B_i)       anchor in :  768 -> 512
    N_{i,j} = T_N(q_{i,j} ; KV of THIS patch)    causal, cache reset at every boundary
    G_{i,j} = (B_i + out_proj(N_{i,j})) / 2      update out:  512 -> 768,  r >= 1
    G_{i,0} = B_i                                r == 0  (boundary keeps the exact vector)

The two projections are `W_BN` and `W_NB` in the write-up -- the same three letters in a different
order, which is easy to misread.  They point in OPPOSITE directions and are not transposes of each
other; the code names say which is which, so prefer them:

    boundary_proj  W_BN  768 -> 512  narrows the patch vector into T_N's width
    out_proj       W_NB  512 -> 768  widens T_N's answer back to the global width (zero-init)

`B_i` (`g_read`) is the trunk output the byte already reads, so the global path is untouched: the
trunk still sees one entry per patch and `T_N` never feeds back into it.  What changes is only
what a non-boundary BYTE reads on the way down.

Two properties this file is built around:

* **step 0 == the baseline, exactly.**  `out_proj` is zero-initialised, so `G = 0.5 * B_i` at
  non-boundary positions -- and the very next op in `SimpleTransition.up` is `up_norm`, an RMSNorm,
  which is scale-invariant.  A uniform 0.5 cancels.  `test_nonboundary.py::test_identity_at_init`
  pins this.
* **FLOPs stay byte-linear.**  Every projection runs on the T byte positions, exactly once; only
  the attention itself moves into per-patch blocks of `ctx` slots, where it is negligible.  A
  2-layer `T_N` at d=512 costs about what 2 more encoder layers cost, not 3.4x that.

Attention scoping is done by GATHERING bytes into `[B, P, ctx, ...]` blocks (slot `o` of block `p`
is byte `start_p + o`) and running an ordinary causal SDPA inside each block.  Slot `o` sees slots
`0..o`, i.e. bytes `start_p..start_p+o` -- the current patch so far and nothing else.  No mask is
needed beyond `is_causal`; slots past the end of a patch are computed and thrown away, and no slot
a real byte uses can ever see one of them (causality forbids looking right).
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from lingua.transformer import FeedForward, RMSNorm


class NonBoundaryBlock(nn.Module):
    """One pre-norm transformer block whose attention is scoped to the current patch."""

    def __init__(self, dim: int, head_dim: int, ctx: int, multiple_of: int = 256,
                 ffn_dim_multiplier: Optional[float] = None, qk_norm: bool = False,
                 norm_eps: float = 1e-5):
        super().__init__()
        assert dim % head_dim == 0
        self.dim, self.head_dim, self.ctx = dim, head_dim, ctx
        self.n_heads = dim // head_dim

        self.attention_norm = RMSNorm(dim, eps=norm_eps)
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)
        self.qk_norm = qk_norm
        if qk_norm:
            self.q_norm = RMSNorm(head_dim, eps=1e-5)
            self.k_norm = RMSNorm(head_dim, eps=1e-5)

        self.ffn_norm = RMSNorm(dim, eps=norm_eps)
        self.feed_forward = FeedForward(dim, 4 * dim, multiple_of, ffn_dim_multiplier)

    def forward(self, x, block_idx, back_idx):
        """x [B,T,D]; block_idx [B,P*ctx] byte per block slot; back_idx [B,T] slot per byte."""
        B, T, D = x.shape
        H, dh, L = self.n_heads, self.head_dim, self.ctx

        h = self.attention_norm(x)
        q, k, v = self.wq(h), self.wk(h), self.wv(h)
        if self.qk_norm:
            q = self.q_norm(q.view(B, T, H, dh)).view(B, T, D)
            k = self.k_norm(k.view(B, T, H, dh)).view(B, T, D)

        # bytes -> per-patch blocks.  [B,T,D] -> [B*P, H, ctx, dh]
        def to_blocks(t):
            g = t.gather(1, block_idx.unsqueeze(-1).expand(-1, -1, D))
            return g.view(B, -1, L, H, dh).permute(0, 1, 3, 2, 4).reshape(-1, H, L, dh)

        o = F.scaled_dot_product_attention(to_blocks(q), to_blocks(k), to_blocks(v), is_causal=True)
        # back to bytes: undo the block layout, then pick each byte's own slot
        o = o.view(B, -1, H, L, dh).permute(0, 1, 3, 2, 4).reshape(B, -1, D)
        o = o.gather(1, back_idx.unsqueeze(-1).expand(-1, -1, D))

        x = x + self.wo(o)
        return x + self.feed_forward(self.ffn_norm(x))

    def init_weights(self, init_std=None, factor=1.0):
        self.attention_norm.reset_parameters()
        self.ffn_norm.reset_parameters()
        if self.qk_norm:
            self.q_norm.reset_parameters()
            self.k_norm.reset_parameters()
        std = init_std or (self.dim ** -0.5)
        for w in (self.wq, self.wk, self.wv, self.wo):
            nn.init.trunc_normal_(w.weight, mean=0.0, std=std, a=-3 * std, b=3 * std)
        self.feed_forward.reset_parameters(init_std, factor)


class NonBoundaryTransformer(nn.Module):
    """`T_N` plus the two projections and the fusion rule.

`anchor` selects what conditions `T_N`, and the four settings form the control ladder:

      boundary  the patch vector B_i the byte actually reads                     (the proposal)
      none      nothing -- T_N is pure extra byte computation                    (-0.0017 vs base)
      const     one LEARNED vector in place of B_i, same projections and params.
                Keeps "T_N gets an anchor input"; removes that the anchor varies per patch, and
                with it the gradient path from T_N into the trunk.
      detach    B_i itself but `.detach()`ed.  Keeps the per-patch signal, removes ONLY the
                gradient path.  `const` and `detach` together separate "T_N reads patch content"
                from "T_N's gradients reshape the trunk" -- `none` alone cannot.

    A frozen-backbone version of the `none` control (`reports/patch_lag/summary.md`) matched the
    treatment to within 0.00004 BPB.  Trained jointly it does not: see reports/nb/summary.md.
    """

    def __init__(self, d_local: int, d_glob: int, layers: int, dim: int, head_dim: int,
                 ctx: int = 16, fusion: str = "mean", anchor: str = "boundary",
                 multiple_of: int = 256, ffn_dim_multiplier: Optional[float] = None,
                 qk_norm: bool = False, norm_eps: float = 1e-5):
        super().__init__()
        assert fusion in ("mean", "sum")
        assert anchor in ("boundary", "none", "const", "detach")
        assert layers >= 1
        self.d_local, self.d_glob, self.ctx = d_local, d_glob, ctx
        self.dim, self.fusion, self.anchor = dim, fusion, anchor
        self.boundary_cond = anchor != "none"   # kept: older checkpoints/configs read this name

        self.in_proj = nn.Linear(d_local, dim, bias=False) if dim != d_local else None
        if anchor != "none":
            self.boundary_norm = RMSNorm(d_glob, eps=norm_eps)
            self.boundary_proj = nn.Linear(d_glob, dim, bias=False)   # W_BN, 768->512 (in)
        if anchor == "const":
            # The ANCHOR-CONTENT control.  `boundary_norm` and `boundary_proj` stay, so the
            # parameter count matches the `boundary` arm to within one vector (+768); what is
            # removed is only that the anchor VARIES from patch to patch, and with it the
            # gradient path from T_N back into the trunk.  Adding a bare constant to `x` instead
            # would be absorbed by the next norm and would not be matched in parameters.
            self.const_anchor = nn.Parameter(torch.zeros(d_glob))
        self.pos_emb = nn.Embedding(ctx, dim)                            # offset inside the patch

        self.layers = nn.ModuleList([
            NonBoundaryBlock(dim, head_dim, ctx, multiple_of, ffn_dim_multiplier, qk_norm, norm_eps)
            for _ in range(layers)
        ])
        self.out_norm = RMSNorm(dim, eps=norm_eps)
        self.out_proj = nn.Linear(dim, d_glob, bias=False)            # W_NB, 512->768 (out)

    # -- index construction ---------------------------------------------------------------------
    @staticmethod
    def block_indices(idx, repeat_idx, patch_offset, T: int, P: int, ctx: int):
        """Byte<->block-slot maps.

        `idx [B,P]` is the first byte of each patch, `repeat_idx [B,T]` each byte's patch and
        `patch_offset [B,T]` its offset inside that patch.

        block_idx [B, P*ctx] : which byte sits in block slot (p, o)  -> `idx[p] + o`, clamped
        back_idx  [B, T]     : which block slot byte t is            -> `repeat_idx[t]*ctx + off`
        """
        off = torch.arange(ctx, device=idx.device)
        block_idx = (idx[:, :P, None] + off[None, None, :]).clamp_(max=T - 1).flatten(1)
        back_idx = repeat_idx * ctx + patch_offset.clamp(max=ctx - 1)
        return block_idx, back_idx.clamp_(max=P * ctx - 1)

    # -- forward --------------------------------------------------------------------------------
    def forward(self, g_read, res, idx, repeat_idx, patch_offset, P: int):
        """g_read [B,T,d_glob] the patch vector each byte reads; res [B,T,d_local] encoder output.

        Returns the FUSED global read, same shape as `g_read`.
        """
        B, T, _ = res.shape
        block_idx, back_idx = self.block_indices(idx, repeat_idx, patch_offset, T, P, self.ctx)

        x = self.in_proj(res) if self.in_proj is not None else res
        if self.anchor != "none":
            if self.anchor == "const":
                a = self.const_anchor.to(g_read.dtype).expand_as(g_read)
            elif self.anchor == "detach":
                a = g_read.detach()      # same signal, no gradient back into the trunk
            else:
                a = g_read
            x = x + self.boundary_proj(self.boundary_norm(a))
        x = x + self.pos_emb(patch_offset.clamp(max=self.ctx - 1))

        for layer in self.layers:
            x = layer(x, block_idx, back_idx)
        n_hat = self.out_proj(self.out_norm(x))

        # r == 0 keeps the exact patch vector; r >= ctx is outside T_N's window and keeps it too.
        live = ((patch_offset >= 1) & (patch_offset < self.ctx)).unsqueeze(-1)
        fused = g_read + n_hat if self.fusion == "sum" else 0.5 * (g_read + n_hat)
        return torch.where(live, fused, g_read)

    def init_weights(self, init_std=None, factor=1.0):
        std = init_std or (self.dim ** -0.5)
        if self.in_proj is not None:
            s = self.d_local ** -0.5
            nn.init.trunc_normal_(self.in_proj.weight, mean=0.0, std=s, a=-3 * s, b=3 * s)
        if self.anchor != "none":
            self.boundary_norm.reset_parameters()
            s = self.d_glob ** -0.5
            nn.init.trunc_normal_(self.boundary_proj.weight, mean=0.0, std=s, a=-3 * s, b=3 * s)
        if self.anchor == "const":
            # RMSNorm(0) is 0, so a zero init would make the const arm start as `none`.  Start it
            # on the same scale a real patch vector arrives at instead.
            nn.init.normal_(self.const_anchor, mean=0.0, std=1.0)
        nn.init.trunc_normal_(self.pos_emb.weight, mean=0.0, std=std, a=-3 * std, b=3 * std)
        for layer in self.layers:
            layer.init_weights(init_std, factor)
        self.out_norm.reset_parameters()
        # ZERO, deliberately: with mean fusion this makes G = 0.5*B_i, and up_norm (RMSNorm) is
        # scale-invariant, so step 0 is the baseline bit-for-bit.  T_N can only move away from it.
        nn.init.zeros_(self.out_proj.weight)

    def reset_parameters(self, init_std=None, factor=1.0):
        self.init_weights(init_std, factor)
