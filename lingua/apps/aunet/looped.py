"""OnlineBPE-guided adaptive recursion for the flat (single-stack) byte model.

The model is `embed -> one shared Transformer stack -> vocab` (a `dimensions: [d]` config, which
`HierarchicalTransformer` already builds: zero encoders, zero transitions, the stack is `trunk`).
Every byte gets one pass through that stack; the bytes the OnlineBPE parse marks get
`boundary_depth` passes through the SAME parameters instead:

    h1, KV1 = F(x)                       # the ordinary pass, keeps its k/v
    h2      = F(h1, kv_in=KV1)           # q from h1, memory from pass 1
    h3      = F(h2, kv_in=KV1)
    h       = where(boundary, h3, h1)

Two properties make this an adaptive-DEPTH model rather than a 3x deeper one:

  * K/V come from recursion 1 only, so the recurrent passes add no attention memory -- the KV
    cache is the base model's, and each extra pass costs q + attention + o + MLP, not a full block.
  * non-boundary positions output h1, and nothing any position reads is written by recursion
    2/3.  So a decoder can simply SKIP recursions 2/3 at non-boundary positions; the dense
    training path here computes them everywhere only because that is the simpler kernel.

BOUNDARY CONVENTION (verified against apps/aunet/data/regex_cutting.py, 2026-09-09).  With
`bpe_online_placement: root` -- the placement every current BPEByte run uses -- `level_mask[t] == 1`
marks the FIRST BYTE OF THE NEXT PATCH, i.e. a patch START.  `_PLACEMENT_OFF["root"] == 0` and
`online_byte_boundaries` returns `min(e - off, n-1)` for end-exclusive token ends `e`, so the mark
lands on `e`, the first byte of the following token.  This is the leak-free convention: marking
byte `e` needs only bytes `<= e`.  The other convention, `before_root` (`e-1`, the token's LAST
byte), would be the more intuitive place to spend compute -- that byte is the one that has to
predict the first byte of a new word -- but deciding it requires byte `e`, a future-byte leak, and
is not available to a causal model.  So: PATCH STARTS get the extra depth.
"""

from typing import List, Optional, Tuple

import torch
from torch import nn

ROUTINGS = ("online_bpe", "online_bpe_shift", "online_bpe_wide",
            "random", "periodic", "uniform", "learned")


def routing_mask(
    routing: str,
    level_mask: torch.Tensor,
    period: int = 8,
    target_rate: float = 0.0,
) -> torch.Tensor:
    """[B, T] bool: True where the position gets `boundary_depth` passes.

    `level_mask` is the data pipeline's per-byte patch mask (see the module docstring for what a
    1 means).  It is read, never written -- `HierarchicalTransformer.get_pool_mask(force_first=True)`
    zeroes `level_mask[:, 0]` in place on a single-level config, so the caller must build this mask
    BEFORE that call.
    """
    if routing == "online_bpe":
        return level_mask > 0

    if routing in ("online_bpe_shift", "online_bpe_wide"):
        # The byte AFTER a patch start. Still causal: position t+1 is routed because level_mask[t]
        # fired, and that depends only on bytes <= t. The two differ in what they do with it:
        #   shift : route offset 1 INSTEAD of offset 0   -- same rate, different position
        #   wide  : route offset 0 AND offset 1          -- 2x the rate
        # Offsets 0 and 1 carry ~50% and ~19% of the loss, and boundaries are ~4.6 bytes apart, so
        # `wide` lands at ~2x0.218 = 0.436 with almost no overlap.
        b = level_mask > 0
        sh = torch.cat([torch.zeros_like(b[:, :1]), b[:, :-1]], dim=1)
        return (b | sh) if routing == "online_bpe_wide" else sh

    if routing == "uniform":
        return torch.ones_like(level_mask, dtype=torch.bool)

    if routing == "periodic":
        pos = torch.arange(level_mask.shape[1], device=level_mask.device)
        return ((pos % period) == 0).unsqueeze(0).expand_as(level_mask)

    if routing == "random":
        # COUNT-matched to OnlineBPE, per sequence: same number of depth-3 positions in every row,
        # so this control has the same FLOPs as the proposed model batch for batch and the only
        # thing that differs is WHICH positions were picked.  `target_rate > 0` overrides the count
        # with a fixed rate (used by the FLOPs-sanity configs, not by the main control).
        bsz, seqlen = level_mask.shape
        if target_rate > 0:
            k = torch.full((bsz,), int(round(target_rate * seqlen)), device=level_mask.device)
        else:
            k = (level_mask > 0).sum(1)
        scores = torch.rand(bsz, seqlen, device=level_mask.device)
        order = scores.argsort(dim=1)
        rank = torch.empty_like(order)
        rank.scatter_(1, order, torch.arange(seqlen, device=level_mask.device).expand(bsz, seqlen))
        return rank < k.unsqueeze(1)

    if routing == "learned":
        raise ValueError(
            "loop_routing 'learned' has no level_mask-derived mask -- the Router decides. "
            "Call the router on h^(1) and use router_out['hard'] instead.")
    raise ValueError(f"unknown loop_routing {routing!r}; have {sorted(ROUTINGS)}")


class RecursionEmbedding(nn.Module):
    """One learned vector per recursion index, added to that recursion's input.

    Zero-initialised, so a model built with `loop_recursion_embedding: true` is the strictly-shared
    model at step 0 and only diverges if telling the stack which pass it is in actually helps.
    Off by default (plan section 13).
    """

    def __init__(self, depth: int, dim: int):
        super().__init__()
        self.emb = nn.Parameter(torch.zeros(depth, dim))

    def forward(self, h: torch.Tensor, r: int) -> torch.Tensor:
        return h + self.emb[r].to(h.dtype)

    def init_weights(self):
        with torch.no_grad():
            self.emb.zero_()


class RecursionGate(nn.Module):
    """Zero-initialised residual gate on each recurrent update.

        h_r = h_{r-1} + g_{r-1} * (F(h_{r-1}) - h_{r-1})

    WHY.  `F` is pre-norm, so `F(h) = h + delta(h)` and the ungated loop is ALREADY a residual
    update -- what it lacks is a scale.  Measured at init on the real 100M shape, the residual
    stream grows RMS 3.26 -> 6.13 -> 9.16 across the loop and a routed byte leaves the stack with
    ||h3 - h1|| / ||h1|| = 1.97 and cos(h1, h3) = 0.89.  So at step 0 the ungated model hands the
    head a sequence in two different regimes -- 22% of bytes at one scale, 78% at another -- and
    the first thing it has to learn is to undo that.

    With `g = 0` the loop is the IDENTITY: h2 = h3 = h1, so the looped model is bit-for-bit the
    base model at step 0 and every arm starts from the same place.  `g` still gets gradient
    (dL/dg = <dL/dout, delta>), and the stack still gets plenty of gradient through recursion 1
    because the weights are shared -- so nothing is gradient-starved the way a bolted-on module
    would be.  Same principle as nonboundary.py's zero-init `out_proj` and patch_lag.py's
    zero-init updater: a boundary-conditional addition should start as a no-op.

    1-D at minimum, because FSDP2 rejects 0-d parameters.

    Four granularities, all zero-init:

      scalar    [D-1]              one number per recurrent step, applied to the STACK output
      channel   [D-1, dim]         per feature, stack output
      layer     [D-1, L]           per layer, applied INSIDE the pass to that layer's residuals
      sublayer  [D-1, L, 2]        per layer AND per sublayer (attention, FFN)

    `scalar` lets ONE number decide how much an eight-layer update counts, which is a blunt
    instrument -- `layer`/`sublayer` let the model open the loop where it actually pays. Those two
    are applied inside the stack (see BaseTransformer's res_gate), so a zero gate makes every
    block the identity and the whole recurrent pass a no-op, exactly as at the stack level.
    """

    OUTER = ("scalar", "channel")          # applied to the stack output
    INNER = ("layer", "sublayer")          # applied to each block's residuals

    def __init__(self, kind: str, depth: int, dim: int, n_layers: int = 0):
        super().__init__()
        assert kind in self.OUTER + self.INNER, kind
        self.kind = kind
        shape = {"scalar": (depth - 1,), "channel": (depth - 1, dim),
                 "layer": (depth - 1, n_layers), "sublayer": (depth - 1, n_layers, 2)}[kind]
        assert kind in self.OUTER or n_layers > 0, "layer/sublayer gates need n_layers"
        self.g = nn.Parameter(torch.zeros(shape))

    @property
    def inner(self) -> bool:
        return self.kind in self.INNER

    def per_layer(self, r: int) -> torch.Tensor:
        """[L, 2] for the recurrent pass `r`, to hand to the stack as `res_gate`."""
        g = self.g[r - 1]
        return g.unsqueeze(-1).expand(-1, 2) if self.kind == "layer" else g

    def forward(self, h_prev: torch.Tensor, h_new: torch.Tensor, r: int) -> torch.Tensor:
        if self.inner:
            return h_new                    # already applied inside the stack
        g = self.g[r - 1].to(h_new.dtype)
        return h_prev + g * (h_new - h_prev)

    def init_weights(self):
        with torch.no_grad():
            self.g.zero_()


class RecursionLoRA(nn.Module):
    """Per-recursion low-rank adapters on the shared stack (plan items 6 and 7).

    Recursion 1 runs the stack untouched. Recursion r > 1 adds `B_r A_r x` to the output of each
    of the four attention/FFN projections it goes through, so the passes stop being *exactly* the
    same function while still sharing every full-rank weight. `B` is zero-init, so at step 0 the
    model is bit-for-bit the strictly-shared loop and any divergence is something training chose.

    This is the cheapest way to ask the question `deep11` raises: how much of depth's advantage
    over a shared loop is just that its layers are allowed to DIFFER? Rank r costs
    2 * r * dim per adapted projection per recursion -- at rank 8, dim 512, 8 layers, 2 extra
    recursions and 4 projections that is 0.5M parameters against the stack's 27.3M (+1.9%).
    """

    def __init__(self, stack, depth: int, rank: int, targets=("wq", "wo")):
        super().__init__()
        self.depth, self.rank, self.targets = depth, rank, tuple(targets)
        self.A = nn.ParameterList()
        self.B = nn.ParameterList()
        self.shapes = []
        for _ in range(depth - 1):
            for layer in stack.layers:
                for t in self.targets:
                    w = getattr(layer.attention, t).weight       # [out, in]
                    self.A.append(nn.Parameter(torch.empty(rank, w.shape[1])))
                    self.B.append(nn.Parameter(torch.zeros(w.shape[0], rank)))
                    self.shapes.append(tuple(w.shape))
        self.per_recursion = len(self.A) // max(1, depth - 1)

    def init_weights(self):
        with torch.no_grad():
            for a in self.A:
                nn.init.trunc_normal_(a, std=a.shape[1] ** -0.5, a=-3, b=3)
            for b in self.B:
                b.zero_()                     # zero B => zero delta => the shared loop exactly

    def hooks(self, stack, r: int):
        """Register forward hooks that add the recursion-r delta, and return them for removal."""
        out, i = [], (r - 1) * self.per_recursion
        for layer in stack.layers:
            for t in self.targets:
                mod = getattr(layer.attention, t)
                A, B = self.A[i], self.B[i]
                i += 1

                def add(m, inp, o, A=A, B=B):
                    x = inp[0]
                    return o + torch.nn.functional.linear(
                        torch.nn.functional.linear(x, A.to(x.dtype)), B.to(x.dtype))

                out.append(mod.register_forward_hook(add))
        return out


class Router(nn.Module):
    """Learns WHERE to spend the extra recursions (plan section 19).

        p_t = sigmoid(w . RMSNorm(h_t^(1)))        read off recursion 1's state, so causal
        g_t = 1[p_t > tau]                          hard decision at forward time
        g_t^ST = g_t + p_t - stopgrad(p_t)          straight-through, so p_t gets gradient

    `mode="topk"` (the default) fixes the routed fraction by construction; `mode="threshold"`
    uses p_t > tau and needs the budget term below to hold the rate.

    Two auxiliary terms, both optional:

      budget  lambda * (mean(g) - target)^2   holds the routed fraction near OnlineBPE's 0.218,
                                              where g is the STRAIGHT-THROUGH variable, so the
                                              term's value is the real hard rate -- the thing that
                                              sets FLOPs -- while its gradient still flows via p.
                                              Budgeting mean(p) instead leaves the hard rate free:
                                              at init mean(p) = 0.218 but only 7.0% of positions
                                              actually cross tau.
                                              so a learned-routing arm is FLOPs-comparable to
                                              loopbpe instead of buying its loss with compute.
      prior   mu * BCE(p, b)                  supervises the router toward a tokenizer's
                                              boundaries. The target may be the OFFLINE parse,
                                              which peeks at the future -- that is fine, because
                                              it is only ever a training signal; at inference the
                                              router sees h_t alone and stays causal.

    The bias is initialised to logit(target) so the routed fraction starts at the budget rather
    than at 50%, which would spend the first steps of training on 2.3x the intended compute.
    """

    MODE_TOPK, MODE_THRESHOLD = "topk", "threshold"

    def __init__(self, dim: int, target: float = 0.2179, tau: float = 0.5, norm_eps: float = 1e-5,
                 mode: str = "topk"):
        super().__init__()
        from lingua.transformer import RMSNorm
        assert mode in (self.MODE_TOPK, self.MODE_THRESHOLD), mode
        self.norm = RMSNorm(dim, eps=norm_eps)
        self.proj = nn.Linear(dim, 1, bias=True)
        self.target, self.tau, self.mode = float(target), float(tau), mode

    def init_weights(self):
        import math as _m
        self.norm.reset_parameters()
        nn.init.trunc_normal_(self.proj.weight, std=self.proj.in_features ** -0.5, a=-3, b=3)
        with torch.no_grad():
            self.proj.bias.fill_(_m.log(self.target / (1 - self.target)))

    def forward(self, h: torch.Tensor):
        p = torch.sigmoid(self.proj(self.norm(h)).squeeze(-1).float())      # [B, T]
        if self.mode == self.MODE_TOPK:
            # Route the top `target` fraction of each sequence. The rate is then EXACTLY the
            # budget by construction -- no penalty to balance against the LM loss, and the router
            # only has to learn a RANKING, never an absolute level. The threshold form collapses
            # instead: its budget gradient is 2*lambda*(rate-target)/N, diluted across 32,768
            # positions, while the LM gradient on each p_t is concentrated and early in training
            # points DOWN (an untrained h_D is worse than h_1). Measured: routing fell from 7.0%
            # to 0.02% within 20 steps.
            k = max(1, int(round(self.target * h.shape[1])))
            kth = torch.topk(p, k, dim=1).values[:, -1:]
            hard = (p >= kth).to(p.dtype)
        else:
            hard = (p > self.tau).to(p.dtype)
        return p, hard + p - p.detach(), hard.bool()


def looped_forward_sparse(
    stack,
    x: torch.Tensor,
    boundary: torch.Tensor,
    non_boundary_depth: int,
    boundary_depth: int,
    capacity: int,
    attn_impl: str = "fmha",
    aux_out: Optional[list] = None,
    recursion_emb: Optional[RecursionEmbedding] = None,
    gate: Optional["RecursionGate"] = None,
) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """Same function as `looped_forward`, but recursions 2..D run ONLY on the routed positions.

    The dense path computes every recursion at every byte and throws away 78% of it at the output
    mask -- correct, simple, and 2.8x the base model to train. Nothing forces that: recursions
    2..D read recursion 1's K/V and write none of their own, so the routed bytes can simply be
    GATHERED into a short packed sequence, run through the stack against the full memory, and
    scattered back.

    Two details make it equivalent rather than merely similar:

      * RoPE. A gathered byte must be rotated at its ORIGINAL position, and rows of the batch have
        their boundaries in different places -- so the rope table is per-batch here, which is what
        the `freqs_cis.ndim == 5` branch in lingua/transformer.py exists for.
      * Masking. A gathered query at original position p attends to memory j <= p, so the causal
        mask is built from the gathered positions rather than being triangular. Padding slots (rows
        with fewer boundaries than the batch maximum) attend to nothing and are dropped on scatter.

    `test_looped.py::test_sparse_matches_dense` pins the two paths to bf16 tolerance.
    """
    assert 1 <= non_boundary_depth < boundary_depth
    assert non_boundary_depth == 1, "sparse execution assumes un-routed bytes stop at h1"

    h1, kv = stack(x, attn_impl=attn_impl, aux_out=aux_out, return_kv=True)
    B, T, D = h1.shape
    dev = h1.device

    # FIXED capacity, not `counts.max()`. A data-dependent K makes the packed sequence length vary
    # every batch, and torch.compile then recompiles per distinct value -- measured: one recompile
    # per new K, which in training (K ~ 892 +- tens, different every step) would swamp the run.
    # `capacity` is set once from the config as a multiple of the expected boundary count, the same
    # trick MoE routing uses. A row with more routed bytes than `capacity` keeps its LAST ones at
    # h1, so capacity must be chosen with real headroom; at rate 0.218 the default is ~1.8x.
    K = capacity
    counts = boundary.sum(1)
    order = torch.argsort(boundary.to(torch.int8), dim=1, descending=True, stable=True)
    idx = order[:, :K]                                            # [B, K] original positions
    valid = (torch.arange(K, device=dev)[None, :] < counts[:, None])
    idx = torch.where(valid, idx, torch.zeros_like(idx))

    pos = torch.arange(T, device=dev)
    mask = (pos[None, None, :] <= idx[:, :, None]) & valid[:, :, None]   # [B, K, T]
    mask = mask[:, None]                                                 # [B, 1, K, T] for sdpa

    h = h1.gather(1, idx[..., None].expand(-1, -1, D))
    for r in range(1, boundary_depth):
        h_in = recursion_emb(h, r) if recursion_emb is not None else h
        h_new = stack(h_in, tok_idx=idx, mask=mask, attn_impl="sdpa", aux_out=aux_out, kv_in=kv,
                      res_gate=gate.per_layer(r) if (gate is not None and gate.inner) else None)
        h = h_new if gate is None else gate(h, h_new, r)

    # Scatter back. Padding slots must NOT be aimed at a real position: they all carry idx 0, and
    # position 0 is always a boundary (the pipeline forces BOS), so pointing them there lets the
    # padding clobber position 0's h_D with h1 -- and scatter gives no warning about duplicate
    # indices. Send them to a scratch row appended past the end instead, then drop it. Fixed
    # shapes throughout, so this stays compile-friendly.
    buf = torch.cat([h1, h1[:, :1]], dim=1)                       # [B, T+1, D]
    tgt = torch.where(valid, idx, torch.full_like(idx, T))
    buf = buf.scatter(1, tgt[..., None].expand(-1, -1, D), h)
    return buf[:, :T], []


def dedicated_forward(
    stack,
    recursion_stack,
    x: torch.Tensor,
    boundary: torch.Tensor,
    attn_impl: str = "fmha",
    aux_out: Optional[list] = None,
    collect_hidden: bool = False,
) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """Depth 1 shared, depth 2 a SEPARATE stack with its own parameters.

        h1, KV1 = F(x)                  every byte, the ordinary model
        h2      = G(h1, kv_in=KV1)      G's own weights, reusing F's memory
        out     = where(boundary, h2, h1)

    Where this sits between the two things it is not:

      loopbpe      depth 2 re-runs F.  One stack has to be both a one-pass predictor and a
                   setup step for a later pass, and the diagnostic shows it paying for that --
                   its h1 at routed bytes scores 3.4481 BPB against the base model's 2.9284 at
                   the same positions.
      BPEByte      depth 2 IS a separate stack, but it runs on POOLED patch vectors, so it never
                   sees byte detail again. That pooling is where most of the hierarchy's FLOP
                   saving comes from -- attention over ~892 patches instead of 4096 bytes.

    G here keeps full byte-level context (it attends against F's byte K/V) and still only runs
    where the router points. It buys parameters at 21.8% of the FLOPs those parameters would cost
    in a deeper dense model: `loopsep3` has exactly deep11's 37.76M parameters but runs its extra
    three layers on a fifth of the positions.

    Push this design further -- let G attend only to the other boundary positions, at its own
    width -- and it becomes the hierarchical model. This is the middle point, not a third option.
    """
    h1, kv = stack(x, attn_impl=attn_impl, aux_out=aux_out, return_kv=True)

    # WHICH memory does each of G's layers read? In the shared loop the answer is free -- layer i
    # of pass 2 reads layer i of pass 1, same stack, same depth. G has its own depth, so the
    # pairing has to be chosen. Depth-proportional: G's layer j reads trunk layer
    # floor(j * L_F / L_G), so shallow reads shallow and deep reads deep, and it collapses to the
    # identity when the depths match. Indexing kv straight by j instead is wrong in both
    # directions -- it runs off the end when G is deeper (IndexError), and when G is shallower it
    # silently feeds every layer the LOWEST trunk layers' k/v.
    n_f, n_g = len(kv), len(recursion_stack.layers)
    kv_g = [kv[(j * n_f) // n_g] for j in range(n_g)]

    h2 = recursion_stack(h1, attn_impl=attn_impl, aux_out=aux_out, kv_in=kv_g)
    out = torch.where(boundary.unsqueeze(-1), h2, h1)
    return out, ([h1, h2] if collect_hidden else [])


def dedicated_decoder_forward(
    stack,
    recursion_stack,
    decoder,
    bridge,
    x: torch.Tensor,
    boundary: torch.Tensor,
    attn_impl: str = "fmha",
    aux_out: Optional[list] = None,
    broadcast: bool = True,
    collect_hidden: bool = False,
) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """Encoder -> boundary-only stack -> BROADCAST -> decoder.

        h1      = F(x)                        every byte      (the "local" representation)
        h2      = G(h1, kv_in=KV1)            boundary bytes   (the deep, expensive part)
        g_read  = h2 at each byte's CURRENT patch start        (the broadcast)
        h       = h1 + W . g_read             every byte gets BOTH
        y       = D(h)                        every byte

    This exists because of what the diagnostic found. `dedicated_forward` ends in
    `where(boundary, h2, h1)`, so G's output is read by the boundary byte and nobody else: the
    expensive computation happens at 21.8% of positions AND is used at 21.8% of positions, which
    caps what it can fix at the 49.5% of the loss those positions carry. Measured, it saturates --
    going from 8 to 16 dedicated layers (+50% parameters) bought -0.0025 BPB.

    The hierarchy does not have that cap: BPEByte's trunk also runs once per patch, but its
    up-projection hands each patch vector to EVERY byte of that patch, so a boundary-only
    computation improves every prediction. This routine adds exactly that missing step, and
    nothing else -- G still runs at byte resolution against F's byte-level k/v, rather than on a
    pooled patch sequence.

    CAUSALITY. Byte t reads its own patch's start s <= t, and h2[s] is built from bytes <= s. So
    the broadcast never carries information from beyond t. `cummax` over the boundary positions is
    what finds s: the most recent position <= t at which the mask fired.
    """
    h1, kv = stack(x, attn_impl=attn_impl, aux_out=aux_out, return_kv=True)
    n_f, n_g = len(kv), len(recursion_stack.layers)
    kv_g = [kv[(j * n_f) // n_g] for j in range(n_g)]
    h2 = recursion_stack(h1, attn_impl=attn_impl, aux_out=aux_out, kv_in=kv_g)

    if broadcast:
        B, T, D = h1.shape
        pos = torch.arange(T, device=h1.device).expand(B, T)
        start = torch.cummax(torch.where(boundary, pos, torch.full_like(pos, -1)), dim=1).values
        start = start.clamp(min=0)                   # before the first boundary, read position 0
        g_read = h2.gather(1, start.unsqueeze(-1).expand(-1, -1, D))
        h = h1 + bridge(g_read)
    else:
        # The CONTROL. Same parameters, same FLOPs, G still trained and still used -- but its
        # output reaches only the byte that produced it, exactly as in `dedicated_forward`. The
        # decoder then runs on top either way, so the pair isolates REACH and nothing else.
        h = torch.where(boundary.unsqueeze(-1), h2, h1)
    y = decoder(h, attn_impl=attn_impl, aux_out=aux_out)
    return y, ([h1, h2, y] if collect_hidden else [])


def split_forward(
    stack,
    x: torch.Tensor,
    boundary: torch.Tensor,
    prelude: int,
    core: int,
    boundary_depth: int,
    attn_impl: str = "fmha",
    aux_out: Optional[list] = None,
    gate: Optional["RecursionGate"] = None,
    collect_hidden: bool = False,
) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """Prelude -> recurrent CORE -> coda, with only the core looping (plan item: loopbpe-242).

    The stack's layers are read as [0, prelude) prelude, [prelude, prelude+core) core, and the rest
    coda.  Every byte runs prelude and coda exactly once; routed bytes run the core
    `boundary_depth` times, un-routed once:

        p  = prelude(x)                       every byte
        c1 = core(p),  c2 = core(c1), ...     shared weights, shared K/V from c1
        h  = where(boundary, c_D, c_1)
        y  = coda(h)                          every byte

    Why this and not the whole-stack loop: in `loopbpe` the recursion re-runs the byte embedding's
    first contact AND the layers that write the output distribution, which is why its h1 at routed
    bytes measures WORSE than the base model's -- pass 1 there is optimised as a setup step, not as
    a prediction.  Splitting the stack lets the coda always be the last thing the model does, so
    every byte gets a properly-trained readout no matter how many core passes it took.

    K/V is shared from the core's first pass, exactly as in `looped_forward`; the prelude and coda
    are ordinary single passes, so their K/V is what it always was.
    """
    assert 0 < core and prelude >= 0 and prelude + core <= len(stack.layers)
    freq = stack.rope_embeddings(seqlen=stack.max_seqlen)
    from apps.main.transformer import create_causal_mask
    mask = create_causal_mask(x.shape[1], attn_impl, stack.sliding_window)

    def run(layers, h, kv_in=None, return_kv=False, res_gate=None):
        kv_out = [] if return_kv else None
        for i, layer in enumerate(layers):
            o = layer(h, freq, mask=mask, attn_impl=attn_impl, aux_out=aux_out,
                      kv_in=None if kv_in is None else kv_in[i], return_kv=return_kv,
                      res_gate=None if res_gate is None else res_gate[i])
            if return_kv:
                h, kv = o
                kv_out.append(kv)
            else:
                h = o
        return (h, kv_out) if return_kv else h

    L = list(stack.layers)
    pre, cor, cod = L[:prelude], L[prelude:prelude + core], L[prelude + core:]

    h = run(pre, x) if pre else x
    h, kv = run(cor, h, return_kv=True)
    hiddens = [h]
    for r in range(1, boundary_depth):
        h_new = run(cor, h, kv_in=kv,
                    res_gate=gate.per_layer(r) if (gate is not None and gate.inner) else None)
        h = h_new if gate is None else gate(h, h_new, r)
        hiddens.append(h)

    out = torch.where(boundary.unsqueeze(-1), hiddens[boundary_depth - 1], hiddens[0])
    y = run(cod, out) if cod else out
    return y, (hiddens if collect_hidden else [])


def looped_forward(
    stack,
    x: torch.Tensor,
    boundary: torch.Tensor,
    non_boundary_depth: int,
    boundary_depth: int,
    attn_impl: str = "fmha",
    aux_out: Optional[list] = None,
    recursion_emb: Optional[RecursionEmbedding] = None,
    gate: Optional["RecursionGate"] = None,
    kv_mode: str = "shared_first_recursion",
    lora: Optional["RecursionLoRA"] = None,
    router: Optional["Router"] = None,
    router_out: Optional[dict] = None,
    collect_hidden: bool = False,
) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """Dense adaptive-depth pass over `stack` (a `CausalTransformer`).

    Returns `(h_final, hiddens)`.  `hiddens` is empty unless `collect_hidden`, in which case it is
    `[h1, ..., h_boundary_depth]` -- what the recursion-benefit diagnostic (plan section 17) scores.
    """
    assert 1 <= non_boundary_depth < boundary_depth

    share = kv_mode == "shared_first_recursion"
    if share:
        h, kv = stack(x, attn_impl=attn_impl, aux_out=aux_out, return_kv=True)
    else:
        h, kv = stack(x, attn_impl=attn_impl, aux_out=aux_out), None
    hiddens = [h]
    for r in range(1, boundary_depth):
        h_in = recursion_emb(h, r) if recursion_emb is not None else h
        hk = lora.hooks(stack, r) if lora is not None else []
        try:
            h_new = stack(h_in, attn_impl=attn_impl, aux_out=aux_out, kv_in=kv,
                          res_gate=gate.per_layer(r) if (gate is not None and gate.inner) else None)
        finally:
            for hh in hk:
                hh.remove()
        h = h_new if gate is None else gate(h, h_new, r)
        hiddens.append(h)

    lo, hi = hiddens[non_boundary_depth - 1], hiddens[boundary_depth - 1]
    if router is None:
        out = torch.where(boundary.unsqueeze(-1), hi, lo)
    else:
        # Straight-through: the forward value is the hard 0/1 choice, so this is exactly
        # `where(hard, hi, lo)`, but the gradient reaches the router through p.
        p, g, hard = router(hiddens[0])
        out = lo + g.unsqueeze(-1).to(lo.dtype) * (hi - lo)
        if router_out is not None:
            # `hard` must come FROM the router: re-deriving it as p > tau here silently ignored
            # the top-k decision and logged (and routed on) the wrong mask.
            router_out["p"], router_out["g"], router_out["hard"] = p, g, hard
    return out, (hiddens if collect_hidden else [])


# ---------------------------------------------------------------------------------------------
# FLOPs / KV accounting.  The point of reporting these separately (plan section 7) is that the
# nominal recursion count OVERSTATES the compute: a recurrent pass reuses recursion 1's k/v, so it
# pays q + attention + o + MLP but no k/v projection.
# ---------------------------------------------------------------------------------------------

def _ffn_hidden(dim: int, multiple_of: int = 256, ffn_dim_multiplier: Optional[float] = None) -> int:
    """Mirror of lingua.transformer.FeedForward's hidden-size rounding."""
    hidden = int(2 * (4 * dim) / 3)
    if ffn_dim_multiplier is not None:
        hidden = int(ffn_dim_multiplier * hidden)
    return multiple_of * ((hidden + multiple_of - 1) // multiple_of)


def flops_report(
    dim: int,
    n_layers: int,
    head_dim: int,
    n_heads: int,
    n_kv_heads: int,
    vocab_size: int,
    attn_ctx: int,
    boundary_rate: float,
    non_boundary_depth: int = 1,
    boundary_depth: int = 3,
    multiple_of: int = 256,
    ffn_dim_multiplier: Optional[float] = None,
    share_kv: bool = True,
) -> dict:
    """Forward FLOPs per byte, split the way plan section 7 asks for.

    `attn_ctx` is the AVERAGE number of keys a query attends to (seq_len/2 for full causal
    attention over a length-`seq_len` sequence; the window itself once a sliding window is
    shorter than that).
    """
    hidden = _ffn_hidden(dim, multiple_of, ffn_dim_multiplier)
    q_dim, kv_dim = n_heads * head_dim, n_kv_heads * head_dim

    q = 2 * dim * q_dim
    kv = 2 * 2 * dim * kv_dim
    attn = 2 * 2 * attn_ctx * q_dim          # QK^T and AV
    o = 2 * q_dim * dim
    mlp = 2 * 3 * dim * hidden

    base_layer = q + kv + attn + o + mlp
    # shared KV: a recurrent pass skips wk/wv. recursion_specific: it pays for them like any pass.
    rec_layer = base_layer if not share_kv else q + attn + o + mlp
    head = 2 * dim * vocab_size

    base = n_layers * base_layer + head
    extra_per_recursion = n_layers * rec_layer
    n_extra = (boundary_depth - non_boundary_depth) * boundary_rate + (non_boundary_depth - 1)

    total = base + n_extra * extra_per_recursion
    mean_depth = non_boundary_depth + (boundary_depth - non_boundary_depth) * boundary_rate
    return {
        "ffn_hidden": hidden,
        "base_pass_flops": base,
        "recursive_q_attention_flops": n_extra * n_layers * (q + attn + o),
        "recursive_mlp_flops": n_extra * n_layers * mlp,
        "total_flops_per_token": total,
        "relative_flops_vs_base": total / base,
        "boundary_rate": boundary_rate,
        "mean_recursion_count": mean_depth,
        "nominal_multiplier": mean_depth,
        "flops_matched_layers": (total - head) / base_layer,
    }


def kv_bytes_per_token(n_layers: int, n_kv_heads: int, head_dim: int, dtype_bytes: int = 2,
                       boundary_depth: int = 1, share_kv: bool = True) -> int:
    """KV-cache bytes per byte-position.

    With `share_kv` (the default) recursion does NOT enter: the recurrent passes read recursion 1's
    memory and write none of their own, which is the whole point of plan section 15.

    With `recursion_specific` every pass writes its own memory, so the cache grows by
    `boundary_depth`. Worse, it is no longer an ADAPTIVE-depth model at inference: a routed byte's
    recursion r must attend to K^(r) at every earlier position, so every position has to run every
    recursion to supply it. That is why this mode is an ablation of the design choice, not a
    cheaper model -- it prices out at depth x compute AND depth x memory.
    """
    per_pass = n_layers * 2 * n_kv_heads * head_dim * dtype_bytes
    return per_pass * (1 if share_kv else boundary_depth)
