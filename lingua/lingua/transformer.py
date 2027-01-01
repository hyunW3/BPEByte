# Copyright (c) Meta Platforms, Inc. and affiliates.

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Union, Tuple

import torch
from torch import nn
from torch.nn import functional as F
from xformers.ops import fmha, AttentionBias
from torch.nn.attention.flex_attention import (
    BlockMask,
    flex_attention,
    _mask_mod_signature,
)

from lingua import probe

flex_attention_comp = torch.compile(flex_attention)

# A5000/consumer-GPU (sm_86) workaround: the default flex_attention kernel for head_dim=128
# needs ~107KB shared memory but sm_86 caps at ~100KB -> "out of resource" at compile. Gate a
# smaller-footprint kernel (fewer pipeline stages, smaller blocks) behind FLEX_LOWSMEM so it is a
# strict no-op on A100/H100/B200 (where the default autotuned config fits).
import os as _os
def _flex_lowsmem_needed():
    """True on consumer Ampere/Ada GPUs (sm_86/87/89, ~100KB shared mem) where the default
    head_dim=128 flex_attention kernel (~107KB) hits 'out of resource' at compile. Auto-detected so
    A5000/4090 'just work'; A100(8,0)/H100(9,0)/B200 have enough smem -> no-op. FLEX_LOWSMEM env forces it."""
    if _os.environ.get("FLEX_LOWSMEM"):
        return True
    try:
        import torch as _t
        return _t.cuda.is_available() and _t.cuda.get_device_capability() in {(8, 6), (8, 7), (8, 9)}
    except Exception:
        return False

_FLEX_KOPTS = (
    # Only cut pipeline depth (num_stages 3->2) -> ~1/3 less shared mem, enough to clear the
    # sm_86 ~100KB cap (default needed ~107KB), while KEEPING the default block sizes so the
    # kernel stays valid for every attention shape (small BLOCK_N caused device-side asserts in
    # the bt-generation forward).
    {"num_stages": 2} if _flex_lowsmem_needed() else None
)


class InitStdFactor(Enum):
    DISABLED = "disabled"  # Init std is divided by 1.0
    GLOBAL_DEPTH = "global_depth"  # Init std is divided by sqrt(2*n_layers)
    CURRENT_DEPTH = "current_depth"  # Init std is divided by sqrt(2*depth)
    DIM_RATIO = "dim_ratio"  # Init std is divided by model_dim/4096


@dataclass
class BaseTransformerArgs:
    dim: int = 512
    n_layers: int = 8
    head_dim: Optional[int] = None
    n_heads: Optional[int] = None
    n_kv_heads: Optional[int] = None

    ffn_dim_multiplier: Optional[float] = None

    multiple_of: int = 256

    norm_eps: float = 1e-5

    rope_theta: float = 10000.0

    init_base_std: Optional[float] = None
    init_std_factor: str = "disabled"

    max_seqlen: int = 1024

    # --- opt-in architecture flags (all default OFF => the model is bit-identical to before) ---
    # QK-norm: per-head RMSNorm on q and k BEFORE RoPE (Qwen3 / Gemma-2 / OLMo-2 placement).
    # Bounds the attention logits, which is what usually breaks small models at high LR.
    qk_norm: bool = False
    # Value residual (ResFormer, Zhou et al. 2024; also the nanoGPT speedrun's "value embeddings"):
    # every layer above the first mixes its own v with layer 0's v through a learnable scalar,
    # v <- lam*v + (1-lam)*v0, lam init 0.5. Gives every layer a direct path to the input values.
    value_residual: bool = False
    # DenseFormer / Depth-Weighted Averaging (Pagliardini et al. 2024): the input to block i+1 is a
    # LEARNED weighted sum of the stack input and every block output so far, instead of just the
    # last one. L(L+1)/2 + L scalars per stack. Initialised to the identity (weight 1 on the most
    # recent output, 0 elsewhere), so step 0 is exactly the plain residual stack.
    dense_former: bool = False
    # Multi-head Latent Attention (DeepSeek-V2/V3). "mha" (default, unchanged) | "mla".
    # KV is compressed to a rank-`mla_kv_lora_rank` latent and re-expanded per head, and RoPE
    # rides on a separate `mla_rope_head_dim` slice shared across heads (the decoupled-RoPE
    # trick — without it W_uk cannot be folded into W_q at inference). None => derived from
    # head_dim as (2*dh, 3*dh, dh//2), which lands within ~1% of MHA's parameter count.
    attention_type: str = "mha"
    mla_kv_lora_rank: Optional[int] = None
    mla_q_lora_rank: Optional[int] = None
    mla_rope_head_dim: Optional[int] = None


def cross_entropy(pred, target, **kwargs):
    return F.nll_loss(
        F.log_softmax(pred.flatten(end_dim=-2).float(), -1),
        target.flatten(end_dim=-1),
        **kwargs,
    )


def repeat_kv(x: torch.Tensor, n_rep: int, dim: int) -> torch.Tensor:
    """torch.repeat_interleave(x, dim=2, repeats=n_rep)"""
    assert dim == 2, "Only dim=2 is supported. Check the implementation for other dims."
    bs, slen, n_kv_heads, head_dim = x.shape
    if n_rep == 1:
        return x
    return (
        x[:, :, :, None, :]
        .expand(bs, slen, n_kv_heads, n_rep, head_dim)
        .reshape(bs, slen, n_kv_heads * n_rep, head_dim)
    )


def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0):
    """
    Precompute the frequency tensor for complex exponentials (cis) with given dimensions.

    This function calculates a frequency tensor with complex exponentials using the given dimension 'dim'
    and the end index 'end'. The 'theta' parameter scales the frequencies.
    The returned tensor contains complex values in complex64 data type.

    Args:
        dim (int): Dimension of the frequency tensor.
        end (int): End index for precomputing frequencies.
        theta (float, optional): Scaling factor for frequency computation. Defaults to 10000.0.

    Returns:
        torch.Tensor: Precomputed frequency tensor with complex exponentials.
    """
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    t = torch.arange(end, device=freqs.device)
    freqs = torch.outer(t, freqs).float()

    cos, sin = freqs.cos(), freqs.sin()

    return torch.stack((cos, -sin, sin, cos), dim=-1).view(*freqs.size(), 2, 2)


def reshape_for_broadcast(freqs_cis: torch.Tensor, x: torch.Tensor, seq_dim: int):
    """
    Reshape frequency tensor for broadcasting it with another tensor.

    This function reshapes the frequency tensor to have the same shape as the target tensor 'x'
    for the purpose of broadcasting the frequency tensor during element-wise operations.

    Args:
        freqs_cis (torch.Tensor): Frequency tensor to be reshaped.
        x (torch.Tensor): Target tensor for broadcasting compatibility.
        seq_dim (int): Sequence dimension index.

    Returns:
        torch.Tensor: Reshaped frequency tensor.
    """
    ndim = x.ndim
    assert 0 <= seq_dim < ndim
    if freqs_cis.ndim == 5:
        # PER-BATCH positions: [B, S, D/2, 2, 2]. Needed when the rows of a batch sit at
        # DIFFERENT absolute positions -- which is exactly what gathering a sparse subset of
        # positions produces (apps/aunet/looped.py's sparse recursion). The ordinary path hands
        # in one [S, D/2, 2, 2] table shared by the whole batch and is untouched.
        assert freqs_cis.shape[:2] == (x.shape[0], x.shape[seq_dim]) and freqs_cis.shape[2] == x.shape[-3], \
            f"batched freqs_cis vs x: {(freqs_cis.shape, x.shape)}"
        shape = [x.shape[0]] + [
            d if i == seq_dim or i == ndim - 3 else 1 for i, d in enumerate(x.shape[1:-2], start=1)
        ] + [2, 2]
        return freqs_cis.view(*shape)
    assert freqs_cis.shape == (
        x.shape[seq_dim],
        x.shape[-3],
        2,
        2,
    ), f"freqs_cis vs x: {(freqs_cis.shape, x.shape)}"
    shape = [
        d if i == seq_dim or i == ndim - 3 else 1 for i, d in enumerate(x.shape[:-2])
    ] + [2, 2]
    return freqs_cis.view(*shape)


def apply_rotary_emb(
    xq: torch.Tensor,
    xk: torch.Tensor,
    seq_dim: int,
    freqs_cis: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    xq_ = xq.reshape(*xq.shape[:-1], -1, 1, 2)  # B S H D -> B S H D/2 1 2
    xk_ = xk.reshape(*xk.shape[:-1], -1, 1, 2)  # B S H D -> B S H D/2 1 2
    freqs_cis = reshape_for_broadcast(
        freqs_cis, xq_, seq_dim
    ).float()  # S D/2 2 2 -> 1 S 1 D/2 2 2
    xq_out = (xq_ * freqs_cis).sum(5).flatten(3)
    xk_out = (xk_ * freqs_cis).sum(5).flatten(3)
    return xq_out.type_as(xq), xk_out.type_as(xk)


def causal_mask(b, h, q_idx, kv_idx):
    return q_idx >= kv_idx


def lengths_to_start_ids(lengths):
    doc_start = lengths.cumsum(0)
    doc_start = doc_start.roll(1)
    doc_start[0] = 0
    return doc_start


def lengths_to_local_ids(lengths):
    assert lengths.ndim == 1
    nb_seqs = lengths.size(0)
    total_seqlen = lengths.sum()
    # This gives the document id of each token
    doc_id = torch.repeat_interleave(lengths)
    # Compute document start for each document
    doc_start = lengths_to_start_ids(lengths)
    # Compute document start for each token
    doc_start = doc_start[doc_id]
    # Compute the position of each token within each document
    tok_id = torch.arange(total_seqlen, device=lengths.device) - doc_start

    return doc_id, tok_id


def generate_doc_mask_mod(
    mask_mod: _mask_mod_signature,
    lengths: torch.Tensor,
    kv_lengths: Optional[torch.Tensor] = None,
) -> _mask_mod_signature:
    """Generates mask mods that apply to inputs to flex attention in the sequence stacked
    format.

    Args:
        mask_mod: The mask mod to apply to the documents
        lengths: Lengths of each document

    Note:
        What is the sequence stacked format? When assembling batches of inputs, we
        take multiple sequences and stack them together to form 1 large sequence. We then
        use masking to ensure that the attention scores are only applied to tokens within
        the same document.

    Example:

    - Square mask
      doc_mask         lengths
      a a b b b c c    2 3 2
    a 1 0 0 0 0 0 0
    a 1 1 0 0 0 0 0
    b 0 0 1 0 0 0 0
    b 0 0 1 1 0 0 0
    b 0 0 1 1 1 0 0
    c 0 0 0 0 0 1 0
    c 0 0 0 0 0 1 1

    """
    kv_lengths = kv_lengths if kv_lengths is not None else lengths
    q_document_id, q_token_id = lengths_to_local_ids(lengths)
    kv_document_id, kv_token_id = lengths_to_local_ids(kv_lengths)
    q_max_idx = lengths.sum() - 1
    kv_max_idx = kv_lengths.sum() - 1

    def doc_mask_mod(b, h, q_idx, kv_idx):
        q_idx_cap = torch.minimum(q_max_idx, q_idx)
        kv_idx_cap = torch.minimum(kv_max_idx, kv_idx)
        valid_idx = (q_idx <= q_max_idx) & (kv_idx <= kv_max_idx)
        same_doc = q_document_id[q_idx_cap] == kv_document_id[kv_idx_cap]
        q_logical = q_token_id[q_idx_cap]
        kv_logical = kv_token_id[kv_idx_cap]
        inner_mask = mask_mod(b, h, q_logical, kv_logical)
        return same_doc & inner_mask & valid_idx

    return doc_mask_mod


# Rotary embedding as in xformer, see if torchtrain implementation is not better. Also might be usefull to make it work with batch*seqlen collapsed.
class RotaryEmbedding(torch.nn.Module):
    """
    RotaryEmbedding Module
    """

    def __init__(self, theta: float, head_dim: int, max_seqlen: int = 1024):
        super().__init__()

        self.theta = theta
        self.head_dim = head_dim
        self.max_seqlen = max_seqlen

        self.register_buffer(
            "freqs_cis",
            precompute_freqs_cis(dim=head_dim, end=max_seqlen, theta=theta),
            persistent=False,
        )

    def reset_parameters(self):
        self.freqs_cis[...] = precompute_freqs_cis(
            dim=self.head_dim, end=self.max_seqlen, theta=self.theta
        )

    def forward(
        self, seqlen: Optional[int] = None, tok_idx: Optional[torch.Tensor] = None
    ):
        """
        Return freqs_cis corresponding to consecutive seqlen positions or the corresponding tok_idx positions
        Args:
            seqlen (int): Contiguous sequence length
            tok_idx (torch.Tensor[int]): Position indices of each token this overrides seqlen

        Returns:
            Tuple(torch.Tensor, torch.Tensor): Embedded input tensor and freqs_cis
        """
        test = (seqlen is not None) or (tok_idx is not None)
        assert test, "Should provide atleast seqlen or tok_idx"
        if tok_idx is not None:
            return self.freqs_cis[tok_idx]
        elif seqlen is not None:
            return self.freqs_cis[0:seqlen]


class RMSNorm(nn.Module):
    """
    Initialize the RMSNorm normalization layer.

    Args:
        dim (int): The dimension of the input tensor.
        eps (float, optional): A small value added to the denominator for numerical stability. Default is 1e-6.

    Attributes:
        eps (float): A small value added to the denominator for numerical stability.
        weight (nn.Parameter): Learnable scaling parameter.

    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x: torch.Tensor):
        return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + self.eps)

    def forward(self, x: torch.Tensor):
        x = probe.log_stats(x, "resid")
        output = self._norm(x.float())
        return (output * self.weight.float()).type_as(x)

    def reset_parameters(self):
        torch.nn.init.ones_(self.weight)  # type: ignore

class TiedLinear(nn.Module):
    def __init__(self, tied_module: nn.Module) -> None:
        super().__init__()
        self.tied_module = tied_module
        if not hasattr(tied_module, "weight"):
            raise AttributeError(
                "Provided module does not have attribute 'weight'. Please check your tied_module."
            )

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.tied_module.weight)

class Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        head_dim: int,
        n_heads: int,
        n_kv_heads: int,
        rope_theta: float,
        qk_norm: bool = False,
        value_residual: bool = False,
    ):
        super().__init__()

        self.dim = dim
        self.head_dim = head_dim
        self.rope_theta = rope_theta
        self.qk_norm = qk_norm
        self.value_residual = value_residual

        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.heads_per_group = self.n_heads // self.n_kv_heads

        self.wq = nn.Linear(
            dim,
            n_heads * head_dim,
            bias=False,
        )
        self.wk = nn.Linear(
            dim,
            n_kv_heads * head_dim,
            bias=False,
        )
        self.wv = nn.Linear(
            dim,
            n_kv_heads * head_dim,
            bias=False,
        )

        self.wo = nn.Linear(
            n_heads * head_dim,
            dim,
            bias=False,
        )

        if self.qk_norm:
            # per-head normalisation: RMSNorm over head_dim, shared across heads
            self.q_norm = RMSNorm(head_dim, eps=1e-5)
            self.k_norm = RMSNorm(head_dim, eps=1e-5)
        if self.value_residual:
            # lam=1 reproduces the plain block exactly; 0.5 is the ResFormer / speedrun init.
            # Shape [1], not a 0-d scalar: FSDP2's fully_shard rejects scalar parameters
            # ("Change lambda_v to a 1D tensor with numel equal to 1").
            self.lambda_v = nn.Parameter(torch.tensor([0.5]))

    def forward(
        self,
        x: torch.Tensor,
        freq_cis: torch.Tensor,
        tok_idx: Optional[torch.Tensor] = None,
        mask: Optional[Union[BlockMask, AttentionBias, str]] = None,
        attn_impl: str = "sdpa",
        v_first: Optional[torch.Tensor] = None,
        return_v: bool = False,
        kv_in: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        return_kv: bool = False,
    ):
        """`kv_in` / `return_kv` exist for the shared-KV recurrent stack (apps/aunet/looped.py).

        `return_kv` hands back this layer's (k, v) AFTER qk-norm and RoPE but BEFORE `repeat_kv`,
        i.e. exactly what a KV cache would hold. `kv_in` skips wk/wv entirely and attends the
        freshly projected q against that memory instead. Both default off, so every existing call
        runs the original code path unchanged.
        """
        # B S D
        bsz, seq_len, dim = x.shape
        xq = self.wq(x.view_as(x))

        output_shape = xq.shape
        # B S D -> B S H D
        xq = xq.view(bsz, seq_len, self.n_heads, self.head_dim)
        if self.qk_norm:
            xq = self.q_norm(xq)

        v_out = None
        kv_out = None
        if kv_in is None:
            xk = self.wk(x.view_as(x)).view(bsz, seq_len, self.n_kv_heads, self.head_dim)
            xv = self.wv(x.view_as(x)).view(bsz, seq_len, self.n_kv_heads, self.head_dim)

            if self.qk_norm:
                xk = self.k_norm(xk)

            if self.value_residual and v_first is not None:
                # mix BEFORE the kv-cache update, so a cached v is already the mixed one
                lam = self.lambda_v.to(xv.dtype).reshape(1, 1, 1, 1)
                xv = lam * xv + (1.0 - lam) * v_first
            v_out = xv

            fc = freq_cis if freq_cis.ndim == 5 else freq_cis[0:seq_len]
            xq, xk = apply_rotary_emb(xq, xk, 1, fc)

            # This condition helps us be easily compatible
            # with inference by adding a pluggable KVCache
            if hasattr(self, "kv_cache"):
                xk, xv = self.kv_cache.update(xk, xv, tok_idx)
            if return_kv:
                kv_out = (xk, xv)
        else:
            # Recurrent pass: q only. The memory was rotated at ITS OWN positions on the pass that
            # produced it, so rotating q here keeps the relative offsets identical to a normal pass.
            fc = freq_cis if freq_cis.ndim == 5 else freq_cis[0:seq_len]
            xq = apply_rotary_emb(xq, xq, 1, fc)[0]
            xk, xv = kv_in

        xk = repeat_kv(xk, self.heads_per_group, dim=2)
        xv = repeat_kv(xv, self.heads_per_group, dim=2)

        output = _dispatch_attention(xq, xk, xv, mask, attn_impl)

        output = self.wo(output.reshape(output_shape))

        if return_v or return_kv:
            extra = (v_out,) if return_v else ()
            extra = extra + ((kv_out,) if return_kv else ())
            return (output,) + extra
        return output

    def reset_parameters(self, init_std=None, factor=1.0):
        init_std = init_std or (self.dim ** (-0.5))
        if self.qk_norm:
            self.q_norm.reset_parameters()
            self.k_norm.reset_parameters()
        if self.value_residual:
            with torch.no_grad():
                self.lambda_v.fill_(0.5)

        for w in [self.wq, self.wk, self.wv]:
            nn.init.trunc_normal_(
                w.weight,
                mean=0.0,
                std=init_std,
                a=-3 * init_std,
                b=3 * init_std,
            )

        nn.init.trunc_normal_(
            self.wo.weight,
            mean=0.0,
            std=init_std / factor,
            a=-3 * init_std,
            b=3 * init_std,
        )



class MLAttention(Attention):
    """Multi-head Latent Attention (DeepSeek-V2/V3).

    KV is projected down to a rank-`kv_lora_rank` latent and re-expanded per head, so what an
    inference cache would hold is the latent, not H full key/value heads. Queries get the same
    low-rank treatment. RoPE rides on a SEPARATE `rope_head_dim` slice that is shared across
    heads (the "decoupled RoPE"): without it the position rotation sits between W_uk and W_q and
    the two can no longer be folded together.

    Deviation from the paper, deliberate: the value head dim is set equal to the query/key head
    dim (nope + rope) instead of nope alone. xformers' `memory_efficient_attention` — the
    training backend here — wants one head dim, and keeping them equal costs ~0 parameters at
    this scale while letting MLA run on the same three backends as MHA.

    Subclasses `Attention` on purpose: `apps/aunet/generate.py` finds attention modules with
    `isinstance(module, Attention)` to wire the KV cache, and a plain `nn.Module` would be
    skipped silently — the exact failure mode that already cost this project a full eval round.
    """

    def __init__(self, dim: int, head_dim: int, n_heads: int, n_kv_heads: int, rope_theta: float,
                 kv_lora_rank=None, q_lora_rank=None, rope_head_dim=None,
                 qk_norm: bool = False, value_residual: bool = False, norm_eps: float = 1e-5):
        nn.Module.__init__(self)
        self.dim = dim
        self.rope_theta = rope_theta
        self.qk_norm = False          # QK-norm is folded into the latent RMSNorms below
        self.value_residual = False   # v is a function of the latent; mixing v0 is ill-defined
        self.dh_nope = head_dim
        self.dh_rope = rope_head_dim or max(16, head_dim // 2)
        self.head_dim = self.dh_nope + self.dh_rope     # what the attention backends see
        self.n_heads = n_heads
        self.n_kv_heads = n_heads
        self.heads_per_group = 1
        self.d_c = kv_lora_rank or 2 * head_dim
        self.d_cq = q_lora_rank or 3 * head_dim

        self.wdkv = nn.Linear(dim, self.d_c, bias=False)
        self.kv_norm = RMSNorm(self.d_c, eps=norm_eps)
        self.wuk = nn.Linear(self.d_c, n_heads * self.dh_nope, bias=False)
        self.wuv = nn.Linear(self.d_c, n_heads * self.head_dim, bias=False)
        self.wkr = nn.Linear(dim, self.dh_rope, bias=False)     # shared across heads

        self.wdq = nn.Linear(dim, self.d_cq, bias=False)
        self.q_latent_norm = RMSNorm(self.d_cq, eps=norm_eps)
        self.wuq = nn.Linear(self.d_cq, n_heads * self.dh_nope, bias=False)
        self.wqr = nn.Linear(self.d_cq, n_heads * self.dh_rope, bias=False)

        self.wo = nn.Linear(n_heads * self.head_dim, dim, bias=False)

    def forward(self, x, freq_cis, tok_idx=None, mask=None, attn_impl: str = "sdpa",
                v_first=None, return_v: bool = False):
        bsz, seq_len, _ = x.shape
        H, dn, dr = self.n_heads, self.dh_nope, self.dh_rope

        c_kv = self.kv_norm(self.wdkv(x))
        k_nope = self.wuk(c_kv).view(bsz, seq_len, H, dn)
        xv = self.wuv(c_kv).view(bsz, seq_len, H, self.head_dim)
        k_rope = self.wkr(x).view(bsz, seq_len, 1, dr).expand(bsz, seq_len, H, dr)

        c_q = self.q_latent_norm(self.wdq(x))
        q_nope = self.wuq(c_q).view(bsz, seq_len, H, dn)
        q_rope = self.wqr(c_q).view(bsz, seq_len, H, dr)

        # rotate ONLY the rope slice. freq_cis is built for the stack's full head_dim, so the
        # first dr/2 frequencies are the low-frequency end of the same table — a subset, not a
        # different scheme.
        fc = freq_cis[0:seq_len, : dr // 2]
        q_rope, k_rope = apply_rotary_emb(q_rope, k_rope.contiguous(), 1, fc)

        xq = torch.cat([q_nope, q_rope], dim=-1)
        xk = torch.cat([k_nope, k_rope], dim=-1)

        if hasattr(self, "kv_cache"):
            xk, xv = self.kv_cache.update(xk, xv, tok_idx)

        output = _dispatch_attention(xq, xk, xv, mask, attn_impl)
        output = self.wo(output.reshape(bsz, seq_len, H * self.head_dim))
        if return_v:
            return output, xv
        return output

    def reset_parameters(self, init_std=None, factor=1.0):
        std_in = init_std or (self.dim ** (-0.5))
        self.kv_norm.reset_parameters()
        self.q_latent_norm.reset_parameters()
        for w, std in ((self.wdkv, std_in), (self.wkr, std_in), (self.wdq, std_in),
                       (self.wuk, self.d_c ** -0.5), (self.wuv, self.d_c ** -0.5),
                       (self.wuq, self.d_cq ** -0.5), (self.wqr, self.d_cq ** -0.5)):
            nn.init.trunc_normal_(w.weight, mean=0.0, std=std, a=-3 * std, b=3 * std)
        std_out = (self.n_heads * self.head_dim) ** -0.5 / factor
        nn.init.trunc_normal_(self.wo.weight, mean=0.0, std=std_out, a=-3 * std_out, b=3 * std_out)


def _dispatch_attention(xq, xk, xv, mask, attn_impl):
    """The three attention backends, shared by MHA and MLA. Inputs are [B, S, H, D]."""
    if attn_impl == "flex_attention":
        assert mask is None or isinstance(mask, BlockMask)
        xq, xk, xv = map(lambda e: e.transpose(1, 2), (xq, xk, xv))
        output = flex_attention_comp(xq, xk, xv, block_mask=mask, kernel_options=_FLEX_KOPTS)
        output = output.transpose(1, 2).contiguous()  # B H S D -> B S H D

    elif attn_impl == "fmha":
        assert mask is None or isinstance(mask, AttentionBias)
        output = fmha.memory_efficient_attention(xq, xk, xv, attn_bias=mask)
        # This uses B S H D instead of B H S D of pytorch

    elif attn_impl == "sdpa":
        xq, xk, xv = map(lambda e: e.transpose(1, 2), (xq, xk, xv))
        assert mask is None or isinstance(mask, (str, torch.Tensor))
        is_causal = (mask == "causal") if isinstance(mask, str) else False
        mask = mask if isinstance(mask, torch.Tensor) else None
        output = F.scaled_dot_product_attention(
            xq,
            xk,
            xv,
            is_causal=is_causal,
            attn_mask=mask,
        )
        output = output.transpose(1, 2).contiguous()  # B H S D -> B S H D
    else:
        raise NotImplementedError(
            f"Attention implementation {attn_impl} not supported"
        )

    return output


class FeedForward(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        multiple_of: int,
        ffn_dim_multiplier: Optional[float],
        mp_size: int = 1,
    ):
        super().__init__()

        hidden_dim = int(2 * hidden_dim / 3)
        if ffn_dim_multiplier is not None:
            hidden_dim = int(ffn_dim_multiplier * hidden_dim)
        hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)
        assert hidden_dim % mp_size == 0

        self.dim = dim
        self.hidden_dim = hidden_dim

        self.w1 = nn.Linear(
            dim,
            hidden_dim,
            bias=False,
        )
        self.w3 = nn.Linear(
            dim,
            hidden_dim,
            bias=False,
        )
        self.w2 = nn.Linear(
            hidden_dim,
            dim,
            bias=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # B S D
        x1 = self.w1(x.view_as(x))
        x3 = self.w3(x.view_as(x))
        output = self.w2(F.silu(x1) * x3)
        return output

    def reset_parameters(self, init_std=None, factor=1.0):
        in_init_std = init_std or (self.dim ** (-0.5))
        out_init_std = init_std or (self.hidden_dim ** (-0.5))
        in_init_std = in_init_std
        out_init_std = out_init_std / factor
        for w in [self.w1, self.w3]:
            nn.init.trunc_normal_(
                w.weight,
                mean=0.0,
                std=in_init_std,
                a=-3 * in_init_std,
                b=3 * in_init_std,
            )
        nn.init.trunc_normal_(
            self.w2.weight,
            mean=0.0,
            std=out_init_std,
            a=-3 * out_init_std,
            b=3 * out_init_std,
        )


class MoEFeedForward(nn.Module):
    """Top-k routed mixture-of-experts FFN, a drop-in for `FeedForward`.

    Sizing convention here: each expert's hidden width is the dense FFN's divided by
    `hidden_div`. With `hidden_div == top_k` the ACTIVE parameters and FLOPs per token match the
    dense baseline exactly, and the arm therefore tests "same compute, more parameters" — the
    claim MoE actually makes. Total parameters grow by n_experts / hidden_div.

    Routing is token-choice softmax top-k with the standard Switch load-balancing auxiliary loss
    (n_experts * sum_i f_i * P_i). The aux term is RETURNED, never stashed on the module: a
    side-effect written during forward is dropped by torch.compile, which this codebase has
    already been bitten by once.
    """

    def __init__(self, dim, hidden_dim, multiple_of, ffn_dim_multiplier,
                 n_experts: int, top_k: int, hidden_div: int):
        super().__init__()
        hidden_dim = int(2 * hidden_dim / 3)
        if ffn_dim_multiplier is not None:
            hidden_dim = int(ffn_dim_multiplier * hidden_dim)
        hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)
        hidden_dim = max(multiple_of, hidden_dim // hidden_div)

        self.dim, self.hidden_dim = dim, hidden_dim
        self.n_experts, self.top_k = n_experts, top_k
        self.w1 = nn.Parameter(torch.empty(n_experts, dim, hidden_dim))
        self.w3 = nn.Parameter(torch.empty(n_experts, dim, hidden_dim))
        self.w2 = nn.Parameter(torch.empty(n_experts, hidden_dim, dim))
        self.router = nn.Linear(dim, n_experts, bias=False)

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        bsz, seqlen, dim = x.shape
        xf = x.reshape(-1, dim)
        logits = self.router(xf).float()
        probs = F.softmax(logits, dim=-1)
        weights, idx = torch.topk(probs, self.top_k, dim=-1)
        weights = weights / weights.sum(-1, keepdim=True)

        out = torch.zeros_like(xf)
        for e in range(self.n_experts):
            sel = idx == e                                    # [N, k]
            tok, slot = sel.nonzero(as_tuple=True)
            if tok.numel() == 0:
                continue
            xe = xf.index_select(0, tok)
            h = F.silu(xe @ self.w1[e]) * (xe @ self.w3[e])
            ye = (h @ self.w2[e]) * weights[tok, slot].unsqueeze(-1).to(xe.dtype)
            out = out.index_add(0, tok, ye)
        out = out.view(bsz, seqlen, dim)

        if not return_aux:
            return out
        # Switch aux loss: fraction of tokens routed to each expert x mean router probability.
        with torch.no_grad():
            counts = torch.zeros(self.n_experts, device=xf.device, dtype=probs.dtype)
            counts.scatter_add_(0, idx.reshape(-1),
                                torch.ones_like(idx.reshape(-1), dtype=probs.dtype))
            f = counts / counts.sum().clamp(min=1)
        P = probs.mean(0)
        return out, self.n_experts * (f * P).sum()

    def reset_parameters(self, init_std=None, factor=1.0):
        in_std = init_std or (self.dim ** (-0.5))
        out_std = (init_std or (self.hidden_dim ** (-0.5))) / factor
        for w in (self.w1, self.w3):
            nn.init.trunc_normal_(w, mean=0.0, std=in_std, a=-3 * in_std, b=3 * in_std)
        nn.init.trunc_normal_(self.w2, mean=0.0, std=out_std, a=-3 * out_std, b=3 * out_std)
        r_std = self.dim ** -0.5
        nn.init.trunc_normal_(self.router.weight, mean=0.0, std=r_std, a=-3 * r_std, b=3 * r_std)


class TransformerBlock(nn.Module):
    def __init__(self, args: BaseTransformerArgs):
        super().__init__()

        assert (args.head_dim is not None) or (
            args.n_heads is not None
        ), "Should specify at least head_dim or n_heads"
        self.head_dim = args.head_dim or args.dim // args.n_heads
        self.n_heads = args.n_heads or args.dim // args.head_dim
        self.n_kv_heads = args.n_kv_heads or self.n_heads
        
        assert self.n_heads % self.n_kv_heads == 0
        assert args.dim % self.n_heads == 0

        if args.attention_type == "mla":
            self.attention = MLAttention(
                dim=args.dim,
                head_dim=self.head_dim,
                n_heads=self.n_heads,
                n_kv_heads=self.n_kv_heads,
                rope_theta=args.rope_theta,
                kv_lora_rank=args.mla_kv_lora_rank,
                q_lora_rank=args.mla_q_lora_rank,
                rope_head_dim=args.mla_rope_head_dim,
                norm_eps=args.norm_eps,
            )
        else:
            self.attention = Attention(
                dim=args.dim,
                head_dim=self.head_dim,
                n_heads=self.n_heads,
                n_kv_heads=self.n_kv_heads,
                rope_theta=args.rope_theta,
                qk_norm=args.qk_norm,
                value_residual=args.value_residual,
            )
        self.feed_forward = FeedForward(
            dim=args.dim,
            hidden_dim=4 * args.dim,
            multiple_of=args.multiple_of,
            ffn_dim_multiplier=args.ffn_dim_multiplier,
        )
        self.attention_norm = RMSNorm(args.dim, eps=args.norm_eps)
        self.ffn_norm = RMSNorm(args.dim, eps=args.norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        freq_cis: torch.Tensor,
        tok_idx: Optional[torch.Tensor] = None,
        mask: Optional[Union[BlockMask, AttentionBias, str]] = None,
        attn_impl: str = "sdpa",
        v_first: Optional[torch.Tensor] = None,
        return_v: bool = False,
        aux_out: Optional[list] = None,
        kv_in: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        return_kv: bool = False,
        res_gate: Optional[torch.Tensor] = None,
    ):
        """`res_gate` (shape [2]) scales this block's two residual updates -- attention and FFN.
        Used only by the recurrent passes of apps/aunet/looped.py, where a zero gate has to make
        the whole block the identity so the loop starts as a no-op. Default None = unscaled."""

        # Pass the value-residual arguments ONLY when they are actually in play. The
        # linear-attention drop-ins (apps/aunet/linear_attn.py) implement the original
        # `Attention.forward` signature and have no `v_first` / `return_v`; handing them those
        # kwargs unconditionally broke every linear-attention config with a TypeError even
        # though value_residual was off.  The shared-KV kwargs follow the same rule.
        attn_kwargs = {}
        if v_first is not None:
            attn_kwargs["v_first"] = v_first
        if return_v:
            attn_kwargs["return_v"] = True
        if kv_in is not None:
            attn_kwargs["kv_in"] = kv_in
        if return_kv:
            attn_kwargs["return_kv"] = True
        attn_out = self.attention(
            self.attention_norm(x),
            freq_cis,
            tok_idx=tok_idx,
            mask=mask,
            attn_impl=attn_impl,
            **attn_kwargs,
        )
        if return_v:
            attn_out, v_out = attn_out
        elif return_kv:
            attn_out, kv_out = attn_out
        h = x + (attn_out if res_gate is None else res_gate[0].to(attn_out.dtype) * attn_out)
        if aux_out is not None and isinstance(self.feed_forward, MoEFeedForward):
            ff, aux = self.feed_forward(self.ffn_norm(h), return_aux=True)
            aux_out.append(aux)
        else:
            ff = self.feed_forward(self.ffn_norm(h))
        out = h + (ff if res_gate is None else res_gate[1].to(ff.dtype) * ff)
        if return_v:
            return out, v_out
        if return_kv:
            return out, kv_out
        return out

    def init_weights(self, init_std=None, factor=1.0):
        self.attention.reset_parameters(init_std, factor)
        self.attention_norm.reset_parameters()

        self.feed_forward.reset_parameters(init_std, factor)
        self.ffn_norm.reset_parameters()


class BaseTransformer(nn.Module):
    def __init__(self, args: BaseTransformerArgs):
        super().__init__()
        self.dim = args.dim
        self.init_base_std = args.init_base_std
        self.init_std_factor = InitStdFactor(args.init_std_factor)
        self.max_seqlen = args.max_seqlen
        self.rope_embeddings = RotaryEmbedding(
            theta=args.rope_theta,
            head_dim=args.head_dim or args.dim // args.n_heads,
            max_seqlen=args.max_seqlen,
        )

        self.value_residual = args.value_residual
        self.dense_former = args.dense_former

        self.layers = nn.ModuleList()
        for _ in range(args.n_layers):
            self.layers.append(TransformerBlock(args))

        if self.dense_former:
            # dwa[i] weights [x_input, out_0, ..., out_i] -> input of block i+1.
            # Parameterised as a DELTA on top of "take the latest output", i.e.
            #     h = out_i + sum_j w[i][j] * outs[j],
            # so the identity initialisation is simply ALL ZEROS. That matters under FSDP2:
            # these are 1-D DTensors, and the obvious `w[-1] = 1.0` init raises
            # "Operator aten.select.int does not have a sharding strategy registered".
            # `zero_()` is sharding-safe, and the last coefficient is still learnable (1 + w[-1]).
            self.dwa = nn.ParameterList(
                [nn.Parameter(torch.zeros(i + 2)) for i in range(args.n_layers)]
            )

        if self.value_residual and len(self.layers) > 0:
            # layer 0 IS the anchor: it never mixes, so it must not carry an unused lambda
            # (an unused parameter is a gradient-less leaf under FSDP).
            a0 = self.layers[0].attention
            a0.value_residual = False
            del a0.lambda_v

    def forward(
        self,
        h,
        tok_idx: Optional[torch.Tensor] = None,
        mask: Optional[Union[BlockMask, AttentionBias, str]] = None,
        attn_impl: str = "sdpa",
        aux_out: Optional[list] = None,
        kv_in: Optional[list] = None,
        return_kv: bool = False,
        res_gate: Optional[torch.Tensor] = None,
    ):

        freq_cis = self.rope_embeddings(seqlen=self.max_seqlen, tok_idx=tok_idx)

        if kv_in is not None or return_kv or res_gate is not None:
            # Shared-KV recurrent pass (apps/aunet/looped.py). `kv_in` is one (k, v) pair per
            # layer, produced by an earlier `return_kv=True` pass over the SAME stack; giving it
            # skips wk/wv and attends this pass's q against that memory. Deliberately its own
            # branch: value_residual and dense_former both rewire what a layer consumes, and
            # apps/aunet/hierarchical.py refuses to combine them with recursion.
            assert not (self.value_residual or self.dense_former), (
                "shared-KV recursion is incompatible with value_residual / dense_former"
            )
            kv_out = [] if return_kv else None
            for i, layer in enumerate(self.layers):
                h = layer(h, freq_cis, tok_idx=tok_idx, mask=mask, attn_impl=attn_impl,
                          aux_out=aux_out, kv_in=None if kv_in is None else kv_in[i],
                          return_kv=return_kv,
                          res_gate=None if res_gate is None else res_gate[i])
                if return_kv:
                    h, kv = h
                    kv_out.append(kv)
            return (h, kv_out) if return_kv else h

        if self.dense_former:
            # Depth-weighted averaging. Kept separate from the value-residual branch because the
            # two are independent knobs; enabling both just nests the loops' effects.
            outs = [h]
            v_first = None
            for i, layer in enumerate(self.layers):
                if self.value_residual and i == 0:
                    h, v_first = layer(h, freq_cis, tok_idx=tok_idx, mask=mask,
                                       attn_impl=attn_impl, return_v=True, aux_out=aux_out)
                else:
                    h = layer(h, freq_cis, tok_idx=tok_idx, mask=mask, attn_impl=attn_impl,
                              v_first=v_first if self.value_residual else None, aux_out=aux_out)
                outs.append(h)
                w = self.dwa[i].to(h.dtype)
                h = h + sum(w[j] * outs[j] for j in range(i + 2))
            return h

        if not self.value_residual:
            for i, layer in enumerate(self.layers):
                h = layer(h, freq_cis, tok_idx=tok_idx, mask=mask, attn_impl=attn_impl, aux_out=aux_out)
            return h

        # value residual: layer 0 exports its v, every later layer mixes it in.
        # The residual is per-STACK (encoder / trunk / decoder each anchor on their own layer 0)
        # because that is where a shared v-space exists — dim and head_dim differ across levels.
        v_first = None
        for i, layer in enumerate(self.layers):
            if i == 0:
                h, v_first = layer(h, freq_cis, tok_idx=tok_idx, mask=mask,
                                   attn_impl=attn_impl, return_v=True, aux_out=aux_out)
            else:
                h = layer(h, freq_cis, tok_idx=tok_idx, mask=mask,
                          attn_impl=attn_impl, v_first=v_first, aux_out=aux_out)
        return h

    def reset_parameters(self):
        # Either use fixed base std or sqrt model dim
        self.rope_embeddings.reset_parameters()

    def init_weights(self):
        self.reset_parameters()
        for depth, layer in enumerate(self.layers):
            factor = {
                InitStdFactor.CURRENT_DEPTH: (2 * (depth + 1)) ** 0.5,
                InitStdFactor.GLOBAL_DEPTH: (2 * (len(self.layers) + 1)) ** 0.5,
                InitStdFactor.DIM_RATIO: self.dim / 4096,
                InitStdFactor.DISABLED: 1.0,
            }[self.init_std_factor]

            layer.init_weights(self.init_base_std, factor)

        if self.dense_former:
            for w in self.dwa:
                with torch.no_grad():
                    w.zero_()          # == identity, see the delta parameterisation above
