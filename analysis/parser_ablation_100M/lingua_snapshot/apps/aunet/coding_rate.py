# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Coding-rate based chunking (ByteFlow Net, arXiv 2603.03583) for AU-Net.
#
# Boundaries are chosen MODEL-SIDE from the first encoder's hidden states h. For each position we
# score the marginal coding rate  dR_t = R(h_1:t) - R(h_1:t-1)  -- the information gain of adding
# position t -- and promote the K highest-dR positions to chunk boundaries (paper eq 12).
#
# This module is a FAITHFUL reproduction of the paper's method only: non-paper deviations
# (learned/EMA thresholds, the L2 trailing-mean normalization, and the Gaussian "rolling_topk")
# have been removed. What remains is exactly the paper's design.
#
# Selection (paper eq 12 + the OpenReview selection ablation):
#   global_topk  : the paper's main method. Top-K over the whole sequence, K = target global
#                  sequence length = round(T / target_ratio) (or the `topk` override, e.g. 3200).
#                  S = {BOS} u argtop-(K-1) of dR_t. Non-causal in selection (paper's teacher-forced
#                  design; content is still causally masked).
#   sliding_topk : the paper's "Sliding-window Top-K (L)" (ablation, rated 'Good'). Causal: position
#                  t is a boundary iff its score is in the top-k of the TRAILING window [t-L+1, t],
#                  k = round(L * p). Rank-based, so it is leak-free.
#
# Score family (both are the paper's standard forms of the lossy coding rate):
#   l2_*     : L2 / Frobenius approximation (Appendix B, eq. 29): with first-order
#              logdet(I+A) ~= tr(A), the marginal is  dR_t \propto ||h_t||^2 . O(T*d), vectorized.
#   exact_*  : the EXACT lossy coding rate marginal (eqs 11-12), full-prefix non-diagonal
#                R_eps(h_1:t) = 1/2 logdet(I_d + (d/eps^2) sum_{s<=t} h_s h_s^T)
#                dR_t = 1/2 log(1 + (d/eps^2) h_t^T M_{t-1}^{-1} h_t)   (matrix-determinant lemma,
#              streamed by a Sherman-Morrison rank-1 inverse scan; O(T*d^2), sequential).

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn


_MODES = (
    "global_topk", "sliding_topk",   # L2 score (eq 29) + Top-K selection (global / sliding-window)
    "exact_global_topk",             # exact score (eqs 11-12) + Global Top-K
)


@dataclass
class CodingRateArgs:
    enabled: bool = False
    mode: str = "global_topk"       # one of _MODES; global_topk = paper's main method
    target_ratio: float = 4.5       # bytes/chunk; sets K = round(T / target_ratio)
    eps2: float = 0.5               # noise variance in R (exact_* only)
    window: int = 2048              # sliding-window length L (sliding_topk only; paper uses 2048)
    topk: Optional[int] = None      # override K for global_topk (paper's global seq length, e.g. 3200)
    # COMPAT-ONLY (unused): kept so checkpoints whose config was dumped by an older coding_rate
    # (quantile-threshold / rolling-buffer variant) still load at eval time. Defaults match the
    # values those older runs wrote, so OmegaConf's strict structured merge accepts them.
    ema_decay: float = 0.99
    tau: Optional[float] = None
    rolling_evict: str = "commit"
    buffer_k: Optional[int] = None
    eval_mode: str = "rolling_topk"


class CodingRateChunker(nn.Module):
    """Turns encoder hidden states h [bsz, seqlen, d_local] into an integer level_mask
    [bsz, seqlen] (value = nb_levels at chunk boundaries, 0 elsewhere) for AU-Net's
    get_pool_mask. Selection is the paper's Top-K (global or sliding-window)."""

    def __init__(self, args: CodingRateArgs, d_local: int):
        super().__init__()
        assert args.mode in _MODES, f"coding_rate.mode={args.mode!r} not in {_MODES}"
        self.mode = args.mode
        self.score_type = "exact" if args.mode.startswith("exact") else "l2"
        self.eps2 = float(args.eps2)
        self.window = int(args.window)
        self.target_ratio = float(args.target_ratio)
        self.p = 1.0 / self.target_ratio       # target fraction of boundaries
        self.topk = args.topk

    # -- coding-rate score -------------------------------------------------------------
    def _score(self, h: torch.Tensor) -> torch.Tensor:
        if self.score_type == "exact":
            return self._marginal_exact(h)                     # paper eqs 11-12 (full log-det)
        return (h.float() ** 2).sum(-1)                        # L2 approx (eq 29): raw ||h_t||^2

    @torch.compiler.disable
    def _marginal_exact(self, h: torch.Tensor) -> torch.Tensor:
        """EXACT lossy coding-rate marginal (paper eqs 11-12), full-prefix non-diagonal:
            R_eps(h_1:t) = 1/2 logdet(I_d + (d/eps^2) * sum_{s<=t} h_s h_s^T)
            dR_t = R(h_1:t) - R(h_1:t-1) = 1/2 log(1 + (d/eps^2) * h_t^T M_{t-1}^{-1} h_t)
        via the matrix-determinant lemma, maintaining M^{-1} by a Sherman-Morrison rank-1
        scan. Cost O(T * d^2), SEQUENTIAL in T -> expensive: small-scale ablation only."""
        B, T, d = h.shape
        h = h.float()
        alpha = d / self.eps2
        Minv = torch.eye(d, device=h.device, dtype=h.dtype).unsqueeze(0).repeat(B, 1, 1)
        dR = h.new_zeros(B, T)
        for t in range(T):
            ht = h[:, t, :].unsqueeze(-1)                       # [B,d,1]
            v = torch.bmm(Minv, ht)                             # [B,d,1] = M^{-1} h_t
            q = (ht * v).sum(1).squeeze(-1)                     # [B] = h_t^T M^{-1} h_t
            denom = 1.0 + alpha * q                             # [B]
            dR[:, t] = 0.5 * torch.log(denom.clamp(min=1e-12))
            Minv = Minv - (alpha / denom).view(B, 1, 1) * torch.bmm(v, v.transpose(1, 2))
        return dR

    # -- selection: Top-K --------------------------------------------------------------
    def _global_topk(self, score: torch.Tensor) -> torch.Tensor:
        """Paper's Global Top-K (eq 12): the K highest-dR positions over the whole sequence.
        K = target global sequence length = `topk` if set else round(T / target_ratio)."""
        s = score.shape[1]
        k = self.topk or max(1, round(s / self.target_ratio))
        k = min(k, s)
        idx = score.topk(k, dim=1).indices
        mask = torch.zeros_like(score, dtype=torch.bool)
        mask.scatter_(1, idx, True)
        return mask

    @torch.compiler.disable
    def _sliding_window_topk(self, score: torch.Tensor) -> torch.Tensor:
        """Paper's 'Sliding-window Top-K (L)' (leak-free): position t is a boundary iff its score
        is within the top-k of the TRAILING window [t-L+1, t], k = round(window_len * p). Causal
        (window <= t). Vectorized via unfold + per-window k-th largest; the -inf front-pad makes
        early partial windows use only their valid entries."""
        B, T = score.shape
        L = min(self.window, T)
        pad = score.new_full((B, L - 1), float("-inf"))
        padded = torch.cat([pad, score], dim=1)                        # [B, T+L-1]
        win = padded.unfold(1, L, 1)                                   # [B, T, L] = window [t-L+1..t]
        n = torch.arange(1, T + 1, device=score.device).clamp(max=L)   # valid count per position
        k = (n.float() * self.p).round().clamp(min=1).long()           # k-th largest, per position
        sd = win.sort(dim=-1, descending=True).values                  # [B, T, L]
        tau_t = sd.gather(2, (k - 1).view(1, T, 1).expand(B, T, 1)).squeeze(-1)   # [B, T]
        return score >= tau_t

    # -- entry point -------------------------------------------------------------------
    @torch.no_grad()
    def forward(self, h: torch.Tensor, nb_levels: int) -> torch.Tensor:
        score = self._score(h)
        if self.mode.endswith("sliding_topk"):
            boundary = self._sliding_window_topk(score)
        else:                                                   # (exact_)global_topk
            boundary = self._global_topk(score)

        level_mask = boundary.long() * nb_levels
        level_mask[:, 0] = nb_levels                            # always keep BOS (paper S = {1})
        return level_mask
