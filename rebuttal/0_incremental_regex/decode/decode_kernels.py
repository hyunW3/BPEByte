"""Model-agnostic decode kernel fixes (import to apply). Same math; bf16 rounding differs only.

1. F.scaled_dot_product_attention with few queries (q_len <= DK_MAXQ, default 64): PyTorch dispatches the
   mem-efficient fmha kernel whenever a mask is given, which costs 34-83 us per call at q_len=1 on an
   RTX A5000 (bandwidth floor 1.4-14 us). Replaced by q.K^T -> fp32 masked softmax -> .V in a compiled
   function (bandwidth-bound triton kernels).
2. nn.Linear on a single row with >= DK_GEMV_MIN weight elements (default 2048*2048): cuBLAS(Lt) picks a
   tensor-core GEMM + split-K for M=1 (450-640 GB/s). Replaced by a compiled (W*x).sum(-1) triton reduction
   (600-680 GB/s).
Both replacements are compiled standalone functions, so they work from eager code, inside CUDA-graph capture
and inside other torch.compile regions. Prefill / training shapes take the original paths.
Switches: DK_ATTN=0 / DK_GEMV=0 disable a fix.
"""
import os
import torch
import torch.nn.functional as F

MAXQ = int(os.environ.get("DK_MAXQ", 64))
GEMV_MIN = int(os.environ.get("DK_GEMV_MIN", 2048 * 2048))
torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 256)
if hasattr(torch._dynamo.config, "recompile_limit"):
    torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 256)

ENABLED = True  # flipped by off(): lets a script compute an unpatched reference in the same process


class off:
    def __enter__(self):
        global ENABLED
        self.prev, ENABLED = ENABLED, False

    def __exit__(self, *a):
        global ENABLED
        ENABLED = self.prev


_sdpa = F.scaled_dot_product_attention


def _attn_math(q, k, v, mask):
    s = torch.matmul(q, k.transpose(-1, -2)).float() * (q.shape[-1] ** -0.5)
    if mask is not None:
        s = s.masked_fill(~mask, float("-inf"))
    return torch.matmul(torch.softmax(s, -1).to(q.dtype), v)


_attn_c = torch.compile(_attn_math, dynamic=False)


def sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kw):
    ok = (ENABLED and query.dim() == 4 and query.shape[-2] <= MAXQ and dropout_p == 0.0 and scale is None and not kw
          and query.shape[1] == key.shape[1]
          and (attn_mask is None or attn_mask.dtype == torch.bool)
          and (not is_causal or query.shape[-2] == 1))
    if ok:
        return _attn_c(query, key, value, attn_mask)
    return _sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, **kw)


def _gemv(w, x):
    return (w * x.reshape(1, -1)).float().sum(-1).to(x.dtype)


_gemv_c = torch.compile(_gemv, dynamic=False)
_linear = torch.nn.Linear.forward


def linear(self, x):
    if ENABLED and self.bias is None and x.numel() == self.in_features and self.weight.numel() >= GEMV_MIN \
            and x.dtype == self.weight.dtype:
        return _gemv_c(self.weight, x).view(*x.shape[:-1], self.out_features)
    return _linear(self, x)


if os.environ.get("DK_ATTN", "1") == "1":
    F.scaled_dot_product_attention = sdpa
    torch.nn.functional.scaled_dot_product_attention = sdpa
if os.environ.get("DK_GEMV", "1") == "1":
    torch.nn.Linear.forward = linear
print(f"[decode_kernels] attn={'on' if F.scaled_dot_product_attention is sdpa else 'off'} (q<={MAXQ}) "
      f"gemv={'on' if torch.nn.Linear.forward is linear else 'off'} (>= {GEMV_MIN})", flush=True)
