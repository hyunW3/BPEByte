"""Linear-attention drop-ins for AU-Net encoder / decoder / trunk layers.

Swaps `TransformerBlock.attention` for a linear-attention op from `flash-linear-attention`
while leaving the block's norms, residuals and FFN untouched, so a mixed stack is exactly the
softmax stack with some layers' attention replaced — nothing else moves.

Interface contract (must match lingua.transformer.Attention.forward):
    forward(x, freq_cis, tok_idx=None, mask=None, attn_impl=...) -> [bsz, seqlen, dim]
`freq_cis` / `mask` / `attn_impl` are accepted and IGNORED: GLA carries its own data-dependent
decay instead of RoPE, and it is causal by construction, so there is no mask to apply. Feeding
it the softmax stack's sliding-window mask would be meaningless.

Requires `fla` (fla-core + flash-linear-attention). The import is deferred to construction time
so that importing this module never breaks a node that has no fla installed.
"""
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class GLAAttention(nn.Module):
    """Gated Linear Attention (Yang et al. 2024) as a drop-in for `Attention`.

    q/k/v/g are built as [bsz, seqlen, n_heads, head_dim] — fla's layout, NOT torch SDPA's
    [bsz, n_heads, seqlen, head_dim]. The forget gate g is per-(head, channel) in log space,
    produced by a low-rank projection then logsigmoid — the standard GLA parameterisation,
    kept in fp32 because the cumulative product over 8192 steps underflows in bf16.
    """

    def __init__(self, dim: int, head_dim: int, n_heads: int, gate_low_rank: int = 16):
        super().__init__()
        self.dim = dim
        self.head_dim = head_dim
        self.n_heads = n_heads
        self.inner = head_dim * n_heads

        self.wq = nn.Linear(dim, self.inner, bias=False)
        self.wk = nn.Linear(dim, self.inner, bias=False)
        self.wv = nn.Linear(dim, self.inner, bias=False)
        self.wo = nn.Linear(self.inner, dim, bias=False)
        # low-rank gate: dim -> r -> inner (keeps the gate cheap next to q/k/v)
        self.gate_low_rank = gate_low_rank
        self.wg1 = nn.Linear(dim, gate_low_rank, bias=False)
        self.wg2 = nn.Linear(gate_low_rank, self.inner, bias=True)

    def forward(self, x, freq_cis=None, tok_idx=None, mask=None, attn_impl: str = "sdpa"):
        from fla.ops.gla import chunk_gla  # deferred: only needed when a GLA layer exists

        bsz, seqlen, _ = x.shape
        # fla kernels take [B, T, H, D] (see `B, T, H, K = k.shape` in fla/ops/gla/chunk.py) —
        # NOT the [B, H, T, D] that torch SDPA uses. Passing the transposed layout still runs and
        # returns finite numbers, but silently treats heads as time: with [B,H,T,D]=[b,8,8192,64]
        # the kernel reads H=8192 heads over T=8 steps. It also made B>4 crash with
        # "Triton Error [CUDA]: invalid argument", because the grid is B*H = b*8192 and b=8
        # exceeds the 65535 CUDA grid limit. Do not transpose here.
        shape = (bsz, seqlen, self.n_heads, self.head_dim)
        q = self.wq(x).view(shape)
        k = self.wk(x).view(shape)
        v = self.wv(x).view(shape)
        # fp32 log-space gate: a bf16 cumulative decay over thousands of steps underflows.
        g = F.logsigmoid(self.wg2(self.wg1(x)).float()).view(shape)

        o, _ = chunk_gla(q, k, v, g)
        return self.wo(o.reshape(bsz, seqlen, self.inner))

    def reset_parameters(self, init_std=None, factor=1.0):
        # Mirrors lingua.transformer.Attention.reset_parameters so mixed stacks initialise
        # identically to the softmax layers they replace.
        init_std = init_std or (self.dim ** (-0.5))
        for w in (self.wq, self.wk, self.wv, self.wg1, self.wg2):
            nn.init.trunc_normal_(w.weight, mean=0.0, std=init_std,
                                  a=-3 * init_std, b=3 * init_std)
        nn.init.trunc_normal_(self.wo.weight, mean=0.0, std=init_std / factor,
                              a=-3 * init_std, b=3 * init_std)
        if self.wg2.bias is not None:
            # start near g=0 in log space (decay ~ sigmoid(0)=0.5) rather than saturated
            nn.init.zeros_(self.wg2.bias)


class GDN2Attention(nn.Module):
    """Gated DeltaNet-2 as a drop-in for `Attention`.

    Mirrors fla.layers.gdn2.GatedDeltaNet2's tensor construction (q/k/v after SiLU, a
    channel-wise log-decay g scaled by a per-head rate, and the two [0,1] gates b/w that
    decouple erase from write), but keeps our block's norms/FFN and our head geometry.
    Layout is fla's [B, T, H, D] — see the note in GLAAttention.
    """

    def __init__(self, dim: int, head_dim: int, n_heads: int):
        super().__init__()
        self.dim, self.head_dim, self.n_heads = dim, head_dim, n_heads
        self.inner = head_dim * n_heads

        self.wq = nn.Linear(dim, self.inner, bias=False)
        self.wk = nn.Linear(dim, self.inner, bias=False)
        self.wv = nn.Linear(dim, self.inner, bias=False)
        self.wo = nn.Linear(self.inner, dim, bias=False)
        # low-rank decay projection, as in fla's f_proj (Linear -> Linear)
        self.f_proj = nn.Sequential(nn.Linear(dim, head_dim, bias=False),
                                    nn.Linear(head_dim, self.inner, bias=False))
        self.b_proj = nn.Linear(dim, self.inner, bias=False)   # erase gate (K axis)
        self.w_proj = nn.Linear(dim, self.inner, bias=False)   # write gate (V axis)
        # per-head decay rate and per-channel softplus bias, initialised as fla does
        self.A_log = nn.Parameter(torch.log(torch.empty(n_heads, dtype=torch.float32).uniform_(1, 16)))
        self.A_log._no_weight_decay = True
        dt = torch.exp(torch.rand(self.inner, dtype=torch.float32)
                       * (math.log(0.1) - math.log(0.001)) + math.log(0.001)).clamp(min=1e-4)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.dt_bias._no_weight_decay = True

    def forward(self, x, freq_cis=None, tok_idx=None, mask=None, attn_impl: str = "sdpa"):
        from fla.ops.gdn2 import chunk_gdn2

        bsz, seqlen, _ = x.shape
        shape = (bsz, seqlen, self.n_heads, self.head_dim)
        q = F.silu(self.wq(x)).view(shape)
        k = F.silu(self.wk(x)).view(shape)
        v = F.silu(self.wv(x)).view(shape)
        g = F.softplus(self.f_proj(x).float() + self.dt_bias).view(shape)
        g = -self.A_log.float().exp().unsqueeze(-1) * g        # per-head rate, broadcast on (H, D)
        b = self.b_proj(x).sigmoid().view(shape)
        w = self.w_proj(x).sigmoid().view(shape)

        o, _ = chunk_gdn2(q=q, k=k, v=v, g=g, b=b, w=w, use_qk_l2norm_in_kernel=True)
        return self.wo(o.reshape(bsz, seqlen, self.inner))

    def reset_parameters(self, init_std=None, factor=1.0):
        init_std = init_std or (self.dim ** (-0.5))
        mods = [self.wq, self.wk, self.wv, self.b_proj, self.w_proj, *self.f_proj]
        for m in mods:
            nn.init.trunc_normal_(m.weight, mean=0.0, std=init_std, a=-3 * init_std, b=3 * init_std)
        nn.init.trunc_normal_(self.wo.weight, mean=0.0, std=init_std / factor,
                              a=-3 * init_std, b=3 * init_std)


class Mamba3Attention(nn.Module):
    """fla's Mamba3 block used in the attention slot.

    Unlike GLA/GDN2 this is not a bare op — fla ships Mamba3 as a complete layer (its own
    in/out projections, conv and gating), so we instantiate it and forward straight through.
    It returns (hidden_states, attentions, past_key_values); we take the first element.
    """

    def __init__(self, dim: int, head_dim: int, n_heads: int):
        super().__init__()
        from fla.layers.mamba3 import Mamba3
        self.dim = dim
        # expand=1 keeps the inner width at `dim`, so the block stays parameter-comparable
        # with the softmax layer it replaces instead of doubling it.
        self.mamba = Mamba3(hidden_size=dim, expand=1, head_dim=head_dim)

    def forward(self, x, freq_cis=None, tok_idx=None, mask=None, attn_impl: str = "sdpa"):
        out = self.mamba(hidden_states=x)
        return out[0] if isinstance(out, tuple) else out

    def reset_parameters(self, init_std=None, factor=1.0):
        # Mamba3 initialises itself in __init__ (A_log, dt_bias, conv are scheme-specific);
        # re-initialising them with the transformer's trunc_normal would break the SSM.
        pass


BUILDERS = {
    "gla": GLAAttention,
    "gdn2": GDN2Attention,
    "mamba3": Mamba3Attention,
}


def parse_layer_spec(spec, n_layers: int):
    """Turn a layer selector into a set of layer indices.

    Accepts:
      None / "" / "none"  -> no layers (pure softmax)
      "all"               -> every layer
      "every2" / "every3" -> every 2nd / 3rd layer, counting from 0
      "0,2"               -> explicit indices
    """
    if spec is None:
        return set()
    if isinstance(spec, (list, tuple)):
        return {int(i) % n_layers for i in spec}
    s = str(spec).strip().lower()
    if s in ("", "none"):
        return set()
    if s == "all":
        return set(range(n_layers))
    if s.startswith("every"):
        step = int(s[5:] or 2)
        return set(range(0, n_layers, step))
    return {int(tok) % n_layers for tok in s.split(",") if tok.strip() != ""}


def apply_linear_attention(transformer, kind: Optional[str], spec, tag: str = ""):
    """Replace `.attention` on the selected layers of an already-built transformer.

    Returns the sorted list of replaced indices (empty when nothing changed), so the caller can
    log exactly which layers went linear — a mixed stack is easy to misconfigure silently.
    """
    if not kind or str(kind).lower() in ("none", "softmax"):
        return []
    idxs = sorted(parse_layer_spec(spec, len(transformer.layers)))
    if not idxs:
        return []
    if kind not in BUILDERS:
        raise ValueError(f"unknown linear attention '{kind}'; have {sorted(BUILDERS)}")
    for i in idxs:
        blk = transformer.layers[i]
        blk.attention = BUILDERS[kind](
            dim=blk.attention.dim if hasattr(blk.attention, "dim") else transformer.dim,
            head_dim=blk.head_dim,
            n_heads=blk.n_heads,
        )
    return idxs
