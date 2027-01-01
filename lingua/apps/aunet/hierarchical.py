# Copyright (c) Meta Platforms, Inc. and affiliates.

from dataclasses import asdict, dataclass, field
from copy import deepcopy
from functools import partial
import math
from typing import List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch.nn.attention.flex_attention import BlockMask
from xformers.ops.fmha import AttentionBias

from apps.aunet.index_matmul import IndexedMatMul
from apps.aunet.coding_rate import CodingRateArgs, CodingRateChunker

from lingua.metrics import get_num_params
from lingua.transformer import (
    RMSNorm,
    BaseTransformer, 
    BaseTransformerArgs,
)

from apps.main.transformer import (
    create_causal_mask,
    cross_entropy,
)

@dataclass
class CausalTransformerArgs(BaseTransformerArgs):
    sliding_window: Optional[int] = None
    # Linear-attention mixing (see apps/aunet/linear_attn.py). `linear_attn` names the op
    # ("gla"), `linear_attn_layers` selects which layers of THIS stack use it
    # ("every2" | "all" | "0,2" | None). Default None => untouched softmax stack.
    linear_attn: Optional[str] = None
    linear_attn_layers: Optional[str] = None

@dataclass
class HierarchicalArgs:
    dimensions: Optional[List[int]] = None
    head_dims: Optional[List[int]] = None
    layers: Optional[List[int]] = None
    sliding_windows: Optional[List[int]] = None
    max_seqlens: Optional[List[int]] = None
    residuals: Optional[List[bool]] = None

    block: BaseTransformerArgs = field(default_factory=BaseTransformerArgs)

    # Coding-rate based chunking (ByteFlow). When enabled, chunk boundaries are computed
    # MODEL-SIDE from the first encoder's hidden states (the data-side level_mask is ignored).
    # Single-level (2-stage) hierarchies only. See coding_rate.py / plan_byteflow.md.
    coding_rate: CodingRateArgs = field(default_factory=CodingRateArgs)

    pooling_type: str = "simple_indexed_matmul"
    # Train/gen boundary-gap fix (flag, default 0 = off): delay each byte's UP-SAMPLE patch read
    # by this many patches, so teacher-forced training conditions on the same margin-delayed
    # committed-patch context the streaming decoder has (at generation up() uses the committed
    # mask, ~commit_margin patches behind). 0 = standard (read the just-completed patch).
    # A constant-margin approximation of the exact per-byte committed_patch_idx (see plan.md).
    patch_read_delay: int = 0
    # --- Pooling experiments (ib_compression.md §7.3) --------------------------------------------------
    # down() currently gathers only the last byte state of each patch and projects it linearly. It does not look
    # inside the patch, so the trunk receives 1.85x less context information than the patch mean (measured, held-out DCLM).
    #   pool_mean_residual : projects the byte mean of the **previous patch** with a zero-init linear layer and adds it
    #                        to the down() output. Using the own patch interior would leak the future (PoC §2); the previous
    #                        patch lies entirely before start_k, so it is causal without a read delay.
    #                        The weights start at 0, so the step-0 model is exactly the same as before.
    #   split_patch_mid    : **Leaks. Do not use.** The midpoint (start_k+start_{k+1})//2 requires knowing the next patch
    #                        start, which is in the midpoint's future. In the perturbation probe, later
    #                        bytes change earlier boundary decisions 44.21% of the time (base: 0.00%).
    #                        scripts/probes/ib_compression/probe_split_causal.py
    #   split_patch_offset : adds a boundary at patch start + c (enabled when c>0). The position depends only on the previous
    #                        boundary, so it is causal (0.00% in the same probe). This is the leak-free version of "more
    #                        slots per patch". The trunk sequence grows, so
    #                        max_seqlens[-1] must be increased as well.
    # Both default to off; when off, the path is identical to the original.
    pool_mean_residual: bool = False
    split_patch_mid: bool = False
    split_patch_offset: int = 0

    seed: int = 42
    vocab_size: int = -1
    lambda_level: float = 0.0
    # Multi-byte prediction (Gloeckle et al. 2024, "Better & Faster LLMs via Multi-token
    # Prediction"). n_future=k gives k independent linear heads on the shared final hidden
    # state: head j predicts byte t+1+j. Training loss is the MEAN CE over all k heads, so
    # gradient flows from every predicted byte, not just the next one. Inference/eval uses
    # head 0 alone, so BPB stays a plain next-byte likelihood and remains comparable to
    # every n_future=1 run.
    # Requires data.n_views = n_future + 1 (view 0 = input, views 1..k = targets t+1..t+k).
    # DEFAULT 1 == the original single-head model, bit-for-bit: one head, target [bsz, seqlen],
    # same parameter count. Every existing config and checkpoint is unaffected.
    n_future: int = 1
    # Linear-attention mixing. `linear_attn` picks the op ("gla"); the two layer
    # selectors say WHICH layers of each stack use it ("every2" | "all" | "0,2" | None).
    # encoder and decoder share one selector because they share their block args.
    # All None (default) => the untouched all-softmax model.
    linear_attn: Optional[str] = None
    linear_attn_enc: Optional[str] = None
    linear_attn_trunk: Optional[str] = None

    # --- Scratchpad pretraining (plans/patch_lag_...) -----------------------------------------
    # 0 = off, and then this file is bit-identical to before.  k > 0 gives every patch a TRANSIENT
    # scratch entry pooled at `start_j + k`, appended after the patch's ordinary entry and read by
    # that patch's own bytes from offset k on.  Nothing else attends to it, so the KV the next
    # patch sees is unchanged -- the global sequence stays one entry per patch.  Frozen 1.3B
    # checkpoints score +0.46 BPB under this (it is out of distribution for them); the point of
    # the flag is to train a model that consumes it natively.
    # `scratchpad_shift` is the scratch entry's RoPE position relative to its patch (1.0 = the
    # next slot, 0.5 = between this patch and the next).
    scratchpad_k: int = 0
    scratchpad_shift: float = 1.0

    # --- OnlineBPE-guided adaptive recursion (apps/aunet/looped.py) ----------------------------
    # FLAT (single-level, `dimensions: [d]`) models only: one shared stack over raw bytes, where the
    # bytes the router picks make `loop_boundary_depth` passes through the SAME parameters instead of
    # one.  Recursions 2..D reuse recursion 1's k/v, so they cost q + attention + o + MLP each and
    # the KV cache stays the base model's.  "" = off, and this file is bit-identical to before.
    #   online_bpe : level_mask > 0, i.e. OnlineBPE PATCH STARTS   (the proposal)
    #   random     : the same NUMBER of positions per sequence, chosen uniformly  (routing control)
    #   periodic   : every `loop_period`-th byte                   (variance-free routing control)
    #   uniform    : every byte                                    (pure weight-sharing/recurrence)
    loop_routing: str = ""
    loop_non_boundary_depth: int = 1
    loop_boundary_depth: int = 3
    loop_kv_mode: str = "shared_first_recursion"   # future: "recursion_specific"
    loop_period: int = 8
    loop_target_rate: float = 0.0   # random routing only; 0 = count-match OnlineBPE per sequence
    loop_recursion_embedding: bool = False
    loop_log_stats: bool = True
    # Zero-initialised residual gate on each recurrent update (looped.py:RecursionGate):
    #   h_r = h_{r-1} + g * (F(h_{r-1}) - h_{r-1}),   g init 0
    # "" = off (the ungated loop, h_r = F(h_{r-1})). With a gate the looped model is bit-for-bit
    # the base model at step 0, which the ungated one is NOT: measured at init on the 100M shape a
    # routed byte leaves the stack at ||h3-h1||/||h1|| = 1.97, so routed and un-routed bytes start
    # in two different regimes. "scalar" = one gate per recurrent step, "channel" = per feature.
    loop_residual_gate: str = ""
    # Per-recursion LoRA (looped.py:RecursionLoRA). 0 = off, and recursions stay EXACTLY tied.
    # rank > 0 lets each recurrent pass deviate from the shared weights by a low-rank delta,
    # zero-initialised, which is the cheap end of "relax weight sharing a little".
    loop_lora_rank: int = 0
    loop_lora_targets: str = "wq,wo"
    # Split the stack into prelude / recurrent core / coda; only the core loops. 0 = whole-stack
    # loop (the default). E.g. layers 8 with loop_prelude 2, loop_core 4 gives the 2-4-2 shape.
    loop_prelude: int = 0
    loop_core: int = 0
    # Run recursions 2..D only on the routed positions instead of everywhere and masking. Provably
    # the same function (test_looped.py::test_sparse_matches_dense, max|d| = 0), just without
    # computing the 78% that gets discarded. Off by default so existing runs are untouched.
    # Dedicated recursion stack: 0 = re-run the shared trunk (the default loop). N > 0 builds a
    # SEPARATE N-layer stack used at the routed positions, reusing the trunk's K/V. Parameters go
    # up by N layers, but those layers only run where the router points.
    loop_recursion_layers: int = 0
    # Layers of a DECODER that runs on every byte after the boundary-only stack's output has been
    # broadcast to it. 0 = no broadcast, G's output reaches only the boundary byte.
    loop_decoder_layers: int = 0
    # False = the control: identical parameters and FLOPs, but G's output reaches only the byte
    # that produced it instead of every byte of its patch. Isolates the broadcast itself.
    loop_broadcast: bool = True
    loop_sparse: bool = False
    # Packed-sequence capacity for the sparse path, as a MULTIPLE of the expected boundary count.
    # Fixed (not data-dependent) so torch.compile sees one shape; 2.0 is ~9 sigma of headroom at
    # the measured 0.218 rate on DCLM.
    loop_sparse_capacity: float = 2.0
    # --- learned router (plan section 19) ------------------------------------------------------
    # `loop_routing: learned` replaces the fixed mask with p_t = sigmoid(w . h_t^(1)) and a
    # straight-through hard decision. Two auxiliary terms, both added to the LM loss:
    #   loop_router_budget * (mean(p) - loop_router_target)^2   keeps the routed fraction at the
    #                                                           OnlineBPE rate, so the arm stays
    #                                                           FLOPs-comparable to loopbpe
    #   loop_router_bce    * BCE(p, level_mask > 0)             supervises it toward a tokenizer's
    #                                                           boundaries; 0 = unsupervised
    # The BCE target comes from whatever the data config produces, so an OFFLINE (future-peeking)
    # parse can be used as the prior without leaking: it is a training signal only, and the router
    # itself reads h_t, which is causal.
    loop_router_target: float = 0.2179
    loop_router_tau: float = 0.5
    loop_router_mode: str = "topk"     # "topk" (rate fixed by construction) | "threshold"
    loop_router_budget: float = 1.0
    loop_router_bce: float = 0.0

    # --- Lightweight residual updater, trained jointly (the l3o_local arm) ---------------------
    # The other way round from the scratchpad: instead of sending the current patch's bytes back
    # through the global trunk, a small head predicts a correction from the frozen-cheap local
    # features and adds it AFTER the up-projection, beside the byte residual.  On a frozen 1.3B
    # this saturates at -0.0026 BPB regardless of what it is fed; the question this flag exists to
    # answer is whether a model TRAINED with it does better.  "" = off (bit-identical).
    updater_kind: str = ""          # "" | "linear" | "attn" | "gread"
    updater_gate: str = "input"
    updater_use_gread: bool = True
    updater_use_offset: bool = True
    updater_ctx: int = 16
    updater_d_head: int = 256
    updater_hidden: int = 0
    updater_depth: int = 1
    # WHERE the head acts.  "lag" = patch_offset >= 1, the patch-lag positions this head was
    # written for.  "start" = patch_offset == 0 instead: 21.8% of bytes but 49.3% of the held-out
    # loss, and structurally out of reach of every patch-lag mechanism (the vector read there is
    # already fresh).  Same parameters and same dense compute either way, so the two isolate WHERE
    # capacity pays from HOW MUCH capacity there is.
    updater_act: str = "lag"        # "lag" | "start" | "all"

    # --- Looped trunk (PoC/loopedBPEByte) -----------------------------------------------------
    # The trunk stack is applied `trunk_loops` times with SHARED weights, so the depth spent at a
    # patch slot can be changed AT INFERENCE without retraining.  That is the whole point: the
    # marginal return of the n-th unit of computation, per difficulty bin, needs many depths, and
    # training one model per depth is unaffordable.
    # `trunk_loops_train` (e.g. "1,2,3,4,6") cycles the count over forward calls during training
    # so the model stays usable at every depth in the list.  Cycling rather than sampling keeps
    # every data-parallel rank on the SAME count -- a per-rank random draw would build different
    # graphs on different ranks and hang the all-reduce.
    trunk_loops: int = 1
    trunk_loops_train: str = ""

    # --- Non-boundary transformer T_N (brainstorming/bpebyte_boundary_nonboundary_experiment.md) -
    # The trunk keeps giving one vector per patch; T_N is a small byte-level stack that runs INSIDE
    # the current patch (KV reset at every boundary) and refreshes what a NON-boundary byte reads:
    #   G = 0.5 * (B_i + W_NB T_N(e + W_BN B_i))  for offset >= 1,   G = B_i at the boundary.
    # `nb_layers: 0` = off and this file is bit-identical to before.  With W_NB zero-init and mean
    # fusion, step 0 is the baseline exactly (up_norm is RMSNorm, so the 0.5 cancels).
    nb_layers: int = 0
    nb_dim: int = 512
    nb_head_dim: int = 64
    nb_ctx: int = 16              # attention window inside the patch; 16 = the IndexedMatMul wrap
    nb_fusion: str = "mean"       # "mean" | "sum"
    nb_boundary_cond: bool = True # legacy name, kept so older configs/checkpoints still load
    # What conditions T_N.  "" defers to nb_boundary_cond (true -> "boundary", false -> "none").
    #   boundary : the patch vector B_i the byte reads          (the proposal)
    #   none     : nothing                                      (pure extra byte computation)
    #   const    : one LEARNED vector in place of B_i           (anchor CONTENT removed, params matched)
    #   detach   : B_i but detached                             (gradient path into the trunk removed)
    nb_anchor: str = ""

    norm_eps: float = 1e-5

    # --- BLT-style hash n-gram byte embeddings (Pagnoni et al. 2024, §"Hash n-gram embeddings") ---
    # For every n in `hash_ngram_sizes`, the n bytes ending at position t are rolling-hashed into
    # `hash_ngram_buckets` slots and the looked-up vector is ADDED to the byte embedding. Strictly
    # causal (an n-gram ending at t only reads bytes <= t) and FLOP-free — it buys the encoder
    # local context through parameters, not compute. None (default) => plain byte embedding.
    hash_ngram_sizes: Optional[List[int]] = None
    hash_ngram_buckets: int = 8192

    # --- Mixture of Experts -----------------------------------------------------------------
    # 0 = off. Experts are `moe_hidden_div`-times narrower than the dense FFN, so with
    # moe_hidden_div == moe_top_k the ACTIVE params/FLOPs per token match the dense baseline and
    # only the TOTAL parameter count grows (by n_experts / hidden_div on the swapped layers).
    # `moe_enc` / `moe_trunk` select which layers of each stack are swapped, same spec grammar as
    # the linear-attention selectors ("all" | "every2" | "0,2" | None).
    moe_num_experts: int = 0
    moe_top_k: int = 2
    moe_hidden_div: int = 2
    moe_aux_coef: float = 0.01
    moe_enc: Optional[str] = None
    moe_trunk: Optional[str] = None

    # Estimates used to avoid having to instantiate an actual model
    @property
    def estimated_non_embed_param_count(self) -> int:
        n_heads = [dim/head_dim for dim, head_dim in zip(self.dimensions, self.head_dims)]
        return estimate_non_embed_param_count(self.dimensions, self.layers, n_heads, self.block.n_kv_heads or n_heads, 4, self.block.ffn_dim_multiplier, self.block.multiple_of)

    @property
    def estimated_param_count(self) -> int:
        vocab_factor = 2
        return self.estimated_non_embed_param_count + vocab_factor*self.dimensions[0]*self.vocab_size

    def non_embed_flops_per_token(self, seq_len: int) -> int:
        max_seqlens = [seq_len] + self.max_seqlens[1:]
        seq_len_ratios = [max_seq_len / seq_len for max_seq_len in max_seqlens]
        n_heads = [dim/head_dim for dim, head_dim in zip(self.dimensions, self.head_dims)]
        
        linear_w = estimate_effective_param_count(self.dimensions, self.layers, seq_len_ratios, n_heads, self.block.n_kv_heads or n_heads, 4, self.block.ffn_dim_multiplier, self.block.multiple_of)

        return estimate_flops_per_token(self.dimensions, self.layers, max_seqlens, seq_len_ratios, self.sliding_windows, linear_w)

    def flops_per_token(self, seq_len: int) -> int:
        seqlens = [seq_len] + self.max_seqlens[1:]
        seq_len_ratios = [max_seq_len / seq_len for max_seq_len in seqlens]

        n_heads = [dim/head_dim for dim, head_dim in zip(self.dimensions, self.head_dims)]

        linear_w = estimate_effective_param_count(self.dimensions, self.layers, seq_len_ratios, n_heads, self.block.n_kv_heads or n_heads, 4, self.block.ffn_dim_multiplier, self.block.multiple_of)
        linear_w += self.dimensions[0]*self.vocab_size

        return estimate_flops_per_token(self.dimensions, self.layers, seqlens, seq_len_ratios, self.sliding_windows, linear_w)

    def tokens_per_second(self, seq_len: int, flops_per_second: int) -> int:
        return flops_per_second / self.flops_per_token(seq_len)

    def mem_usage(self, batch_size: int, seq_len: int) -> tuple[int, int]:
        return estimate_mem_usage(self.dimensions, self.layers, batch_size, seq_len, self.max_seqlens, 4, self.block.ffn_dim_multiplier, self.block.multiple_of, self.vocab_size)

    def max_batch_size(self, max_mem_budget: float = 80e9, seq_len: int = 1024) -> int:
        activation_mem, vocab_mem = self.mem_usage(1, seq_len)
        mem_per_batch = activation_mem + vocab_mem
        return math.floor(max_mem_budget / mem_per_batch)


def estimate_flops_per_token(dimensions: List[int], layers: List[int], seqlens: List[int], seqlens_ratio: List[int], sliding_windows: List[int], num_linear_params: int) -> int:
    """Calculate FLOPs per token for a given model configuration"""
    dimensions = dimensions.copy()
    layers = layers.copy()
    if isinstance(layers, list):
        layers = [l*2 if k < len(layers) - 1 else l for k, l in enumerate(layers)]
    else:
        layers[:, :-1] = layers[:, :-1]*2
    sliding_windows = sliding_windows.copy()
    
    attn_flops = lambda dim, seqlen, n_layers, sliding_window:  6 * dim * seqlen * n_layers * (sliding_window * (2 * seqlen - sliding_window))/(seqlen**2)
    # FLOPs per token is independent of batch size and grad accumulation
    if isinstance(dimensions, list):
        attn_flops = sum(attn_flops(dim, seqlen, n_layers, min(seqlen, sliding_window))*ratio for dim, seqlen, sliding_window, n_layers, ratio in zip(dimensions, seqlens, sliding_windows, layers, seqlens_ratio))
    else:
        sliding_windows = np.minimum(seqlens, sliding_windows)
        attn_flops = ((6 * dimensions * layers * (seqlens * (sliding_windows * (2 * seqlens - sliding_windows))/(seqlens**2)))*seqlens_ratio).sum(axis=1)
    total_flops = attn_flops + 6 * num_linear_params

    return total_flops

def estimate_non_embed_param_count(dimensions: List[int], layers: List[int], n_heads: List[int], n_kv_heads: int, ffn_exp: float, ffn_dim_multiplier: float, multiple_of: int) -> int:
    """Estimate number of parameters in the model (excluding embeddings)"""
    dimensions = dimensions.copy()
    layers = layers.copy()
    if isinstance(layers, list):
        layers = [l*2 if k < len(layers) - 1 else l for k, l in enumerate(layers)]
    else:
        layers[:, :-1] = layers[:, :-1]*2
    n_heads = n_heads.copy()
    n_kv_heads = n_heads.copy()
    ffn_dim_multiplier = ffn_dim_multiplier if ffn_dim_multiplier is not None else 1.0
    if isinstance(ffn_dim_multiplier, (float, int)):
        lffn_dim = [math.ceil(int(int(2*(dim * ffn_exp)/3) * ffn_dim_multiplier) / multiple_of) * multiple_of for dim in dimensions]
    else:
        lffn_dim = np.ceil(np.floor((np.floor(2*(dimensions * ffn_exp)/3)) * ffn_dim_multiplier[..., None]) / multiple_of[..., None]) * multiple_of[..., None]

    params_per_layer = lambda dim, n_heads, n_kv_heads, ffn_dim: (
        # QKV projections
        dim * dim +  # Q
        2 * dim * dim * (n_kv_heads / n_heads) +  # K,V with kv_heads
        # Output projection
        dim * dim +
        # FFN
        3 * dim * ffn_dim
    )

    if isinstance(dimensions, list):
        return sum(nlayers*params_per_layer(dim, n_heads, n_kv_heads, ffn_dim) for dim, n_heads, n_kv_heads, ffn_dim, nlayers in zip(dimensions, n_heads, n_kv_heads, lffn_dim, layers))
    else:
        return ((dimensions * dimensions + 2 * dimensions * dimensions * (n_kv_heads / n_heads)[..., None] + dimensions * dimensions + 3 * dimensions * lffn_dim) * layers).sum(axis=1)

def estimate_mem_usage(dimensions: List[int], layers: List[int], batch_size: int, seq_len: int, max_seqlens: List[int], ffn_exp: float, ffn_dim_multiplier: float, multiple_of: int, vocab_size: int) -> tuple[int, int]:
    """Estimate memory usage for model with given parameters (without requiring a TrainArgs object)"""
    nb_dim_tensors = 8
    nb_ffn_tensors = 3
    nb_bytes_per_activation = 2

    ffn_dim_multiplier = ffn_dim_multiplier if ffn_dim_multiplier is not None else 1.0
    
    n_layers = [l*2 if k < len(layers) - 1 else l for k, l in enumerate(layers)] 
    ffn_dims = [math.ceil(int(int(2*(d * ffn_exp)/3) * ffn_dim_multiplier) / multiple_of) * multiple_of for d in dimensions]
    seq_lens = [seq_len] + max_seqlens[1:]

    activation_mem = lambda dim, ffn_dim, n_layers, batch_size, seq_len: nb_bytes_per_activation*(nb_dim_tensors*dim+nb_ffn_tensors*ffn_dim)*batch_size*seq_len*n_layers

    # Model activations memory
    activation_mem = sum(activation_mem(dim, ffn_dim, n_layers, batch_size, seq_len) for dim, ffn_dim, n_layers, seq_len in zip(dimensions, ffn_dims, n_layers, seq_lens))*1.2 # 20% margin... better bound for later
    # Memory for handling vocab operations (embeddings, output layer)
    vocab_mem = sum([nb_bytes_per_activation*2*vocab_size*batch_size*seq_len for seq_len in seq_lens])
    
    return activation_mem, vocab_mem

def estimate_effective_param_count(dimensions: List[int], layers: List[int], seq_len_ratios: List[int], n_heads: List[int], n_kv_heads: int, ffn_exp: float, ffn_dim_multiplier: float, multiple_of: int) -> int:
    """Calculate number of parameters in the model (excluding embeddings)"""
    dimensions = dimensions.copy()
    layers = layers.copy()
    if isinstance(layers, list):
        layers = [l*2 if k < len(layers) - 1 else l for k, l in enumerate(layers)]
    else:
        layers[:, :-1] = layers[:, :-1]*2
    n_heads = n_heads.copy()
    n_kv_heads = n_heads.copy()
    ffn_dim_multiplier = ffn_dim_multiplier if ffn_dim_multiplier is not None else 1.0
    if isinstance(ffn_dim_multiplier, (float, int)):
        lffn_dim = [math.ceil(int(int(2*(dim * ffn_exp)/3) * ffn_dim_multiplier) / multiple_of) * multiple_of for dim in dimensions]
    else:
        lffn_dim = np.ceil(np.floor((np.floor(2*(dimensions * ffn_exp)/3)) * ffn_dim_multiplier[..., None]) / multiple_of[..., None]) * multiple_of[..., None]
    
    def params_per_layer(dim, n_heads, n_kv_heads, ffn_dim):
        return dim * dim +  2 * dim * dim * (n_kv_heads / n_heads) +  dim * dim + 3 * dim * ffn_dim

    if isinstance(dimensions, list):
        return sum(nlayers*seq_len_ratio*params_per_layer(dim, n_heads, n_kv_heads, ffn_dim) for dim, n_heads, n_kv_heads, ffn_dim, nlayers, seq_len_ratio in zip(dimensions, n_heads, n_kv_heads, lffn_dim, layers, seq_len_ratios))
    else:
        return ((dimensions * dimensions + 2 * dimensions * dimensions * (n_kv_heads / n_heads)[..., None] + dimensions * dimensions + 3 * dimensions * lffn_dim) * layers * seq_len_ratios).sum(axis=1)
    
def attention_flops_per_token(n_layers, seq_len, dim, causal):
    # Formula from https://github.com/Dao-AILab/flash-attention/blob/main/benchmarks/benchmark_flash_attention.py#L27-L30
    return 3.5 * (4 * n_layers * seq_len * dim // (2 if causal else 1))


def get_num_flop_per_token(
    num_non_embed_params: int, n_layers: int, dim: int, seq_len: int
) -> int:
    return 6 * num_non_embed_params + attention_flops_per_token(
        n_layers, seq_len, dim, True
    )

class CausalTransformer(BaseTransformer):
    def __init__(self, args: CausalTransformerArgs):
        super().__init__(args)

        self.n_layers = args.n_layers
        self.sliding_window = args.sliding_window
        self.dim = args.dim
        self.max_seqlen = args.max_seqlen

        # Swap the selected layers' attention for a linear-attention op. Done AFTER the softmax
        # stack is built, so an unset config leaves this class byte-identical to before.
        from apps.aunet.linear_attn import apply_linear_attention
        self.linear_attn_idxs = apply_linear_attention(
            self, getattr(args, "linear_attn", None), getattr(args, "linear_attn_layers", None))

        self.num_params = get_num_params(self)

    def forward(
        self,
        h: torch.Tensor,
        tok_idx: Optional[torch.Tensor] = None,
        mask: Optional[Union[BlockMask, AttentionBias, torch.Tensor, str]] = None,
        attn_impl: str = "fmha",
        aux_out: Optional[list] = None,
        kv_in: Optional[list] = None,
        return_kv: bool = False,
        res_gate: Optional[torch.Tensor] = None,
    ):
        bsz, seqlen, dim = h.shape

        mask = (
            mask
            if mask is not None
            else create_causal_mask(seqlen, attn_impl, self.sliding_window)
        )

        return super().forward(h, tok_idx=tok_idx, mask=mask, attn_impl=attn_impl,
                               aux_out=aux_out, kv_in=kv_in, return_kv=return_kv,
                               res_gate=res_gate)

    def flops_per_token(self):
        atten_s = min(self.max_seqlen, self.sliding_window or float("inf"))
        lin_flops = get_num_flop_per_token(
            self.num_params, self.n_layers, self.dim, atten_s
        )
        return lin_flops

def non_parametric_trans_down(x:  torch.Tensor, expand_idx: torch.Tensor, features_weight: torch.Tensor, features_ratio: int):
    features_weight = features_weight.to(dtype=x.dtype)
    return x[:, :, expand_idx] * features_weight[None, None, :] + x[:, :, expand_idx].roll(features_ratio, -1) * (1 - features_weight[None, None, :])

def non_parametic_trans_up(x: torch.Tensor, features_ratio: int):
    bsz, seqlen, dim = x.shape
    return x.view(bsz, seqlen, dim//features_ratio, features_ratio).mean(-1)

class MaxSumMask(nn.Module):
    def __init__(self, seq_len: int, numel: int):
        """
        Initialize the ConstantSumMask class with numel and arange as attributes.

        Args:
            numel (int): The maximum number of True values that should remain in each row.
            seq_len (int): The length of the sequence (second dimension of the mask tensor).
        """
        super().__init__()
        self.numel = numel
        self.seq_len = seq_len

    def forward(self, mask: torch.Tensor) -> torch.Tensor:
        """
        Truncate the number of True values in the mask to numel from left to right,
        then add remaining True values at the end to ensure exactly numel are True.

        Args:
            mask (torch.Tensor): A boolean mask tensor of shape (batch_size, seq_len).

        Returns:
            torch.Tensor: A boolean mask tensor with exactly numel True values per row.
        """
        idxs = (~mask).squeeze().int().argsort(stable=True)
        idxs = idxs[:, : self.numel]

        return idxs

class SimpleTransition(nn.Module):
    def __init__(
        self, seqlen_in, seqlen_out, dim_in, dim_out, head_dim, rope_theta, eps_norm, non_parametric: bool = False, indexed_matmul: bool = False, repeat: bool = False, patch_read_delay: int = 0,
        pool_mean_residual: bool = False,
    ):
        super().__init__()
        self.seqlen_in = seqlen_in
        self.seqlen_out = seqlen_out
        self.dim_in = dim_in
        self.dim_out = dim_out
        self.non_parametric = non_parametric
        self.repeat = repeat
        self.indexed_matmul = indexed_matmul
        self.patch_read_delay = patch_read_delay
        self.max_sum_mask = MaxSumMask(seqlen_in, seqlen_out)
        self.pool_mean_residual = pool_mean_residual

        if not self.non_parametric:
            self.down_norm = RMSNorm(dim_in, eps=eps_norm)
            self.trans_down = nn.Linear(dim_in, dim_out, bias=False)
            self.up_norm = RMSNorm(dim_out, eps=eps_norm)
            self.trans_up = nn.Linear(dim_out, dim_in, bias=False)
        else:
            assert dim_out % dim_in == 0, f"dim_out {dim_out} must be a multiple of dim_in {dim_in}"
            features_ratio = dim_out // dim_in
            self.features_ratio = features_ratio
            self.register_buffer("features_weight", (torch.arange(1, features_ratio+1)/features_ratio).repeat(dim_in), persistent=True)
            self.register_buffer("expand_idx", torch.arange(dim_in).repeat_interleave(features_ratio), persistent=True)
            if dim_out == dim_in:
                self.trans_down = lambda x, **kwargs: x
                self.trans_up = lambda x: x
            else:
                self.trans_down = non_parametric_trans_down
                self.trans_up = partial(non_parametic_trans_up, features_ratio=features_ratio)

        if self.pool_mean_residual:
            assert not non_parametric, "mean residual is only used on the parametric path"
            self.mean_norm = RMSNorm(dim_in, eps=eps_norm)
            self.trans_down_mean = nn.Linear(dim_in, dim_out, bias=False)

        if self.indexed_matmul:
            self.max_pos = 16
            self.repeat = True
            self.indexed_linear = IndexedMatMul(self.max_pos, dim_out, dim_in)
            if self.non_parametric:
                self.indexed_norm = RMSNorm(dim_out, eps=eps_norm)

        if self.repeat:
            self.max_pos = 16
            self.register_buffer("position", torch.arange(seqlen_in), persistent=False)
            if not self.indexed_matmul:
                self.pos_encoding = torch.nn.Embedding(self.max_pos, dim_out)

    def down(self, x, mask, freq_cis, mask_idx=None, position=None):
        # For generation
        if mask_idx is not None:
            assert not self.training
            if mask_idx.numel() == 0:
                return x
            idx = mask_idx
        else:
            idx = self.idx = self.max_sum_mask(mask)

        x_seq = x
        x = x.gather(1, idx.unsqueeze(-1).expand(-1, -1, self.dim_in))

        if hasattr(self, "down_norm"):
            x = self.down_norm(x)

        self.trans_down_kwargs = {}
        if self.non_parametric:
            self.trans_down_kwargs = {'expand_idx':self.expand_idx, 'features_weight':self.features_weight, 'features_ratio':self.features_ratio}
        
        out = self.trans_down(x, **self.trans_down_kwargs)

        if self.pool_mean_residual:
            out = out + self.trans_down_mean(self.mean_norm(self._patch_mean(x_seq, idx)))

        return out

    def _patch_mean(self, x_seq, idx):
        """Mean byte state of the **previous** patch. idx[k] is the START byte of patch k (root placement).

        Causality (PoC/PoC_down_pooling.md §2): byte t reads trunk token number cumsum(mask)[t], and
        the earliest t that reads token k is t = start_k. So token k may depend only on bytes <= start_k.
        Averaging over the own patch brings in bytes after start_k, i.e. a future leak;
        the -0.062 BPB of the 2026-06-29 A1 experiment was attributed to that leak. Hence the token of patch k
        receives the mean of patch **k-1**, which lies entirely before start_k and is causal without a read delay.

        Implemented with scatter_add. A full-sequence cumsum keeps B x S x d in fp32 in autograd and
        uses a lot of memory at length 8192 (measured 74GB/80GB). Segment sums need only B x n_patch x d.
        """
        B, S, d = x_seq.shape
        n = idx.shape[1]
        if S == 1:
            return x_seq.new_zeros(B, n, d)
        pos = torch.arange(S, device=x_seq.device).unsqueeze(0).expand(B, S)
        pid = (torch.searchsorted(idx, pos, right=True) - 1).clamp(min=0, max=n - 1)
        sums = x_seq.new_zeros(B, n, d, dtype=torch.float32).scatter_add_(
            1, pid.unsqueeze(-1).expand(-1, -1, d), x_seq.float())
        cnts = x_seq.new_zeros(B, n, dtype=torch.float32).scatter_add_(
            1, pid, torch.ones_like(pid, dtype=torch.float32))
        mean_k = sums / cnts.clamp(min=1).unsqueeze(-1)          # mean of patch k itself
        out = torch.cat([torch.zeros_like(mean_k[:, :1]), mean_k[:, :-1]], 1)   # shift by one -> k-1
        return out.to(x_seq.dtype)

    def up(self, x, res, mask, freq_cis, mask_idx=None, position=None, repeat_idx=None,
           committed_patch_idx=None):
        if mask_idx is not None:
            assert not self.training
            if not self.repeat and mask_idx.numel() == 0:
                return torch.zeros_like(res)
            idx = mask_idx
        else:
            idx = self.idx

        if self.repeat:
            if position is not None:
                assert not self.training

                if hasattr(self, "up_norm"):
                    x = self.up_norm(x)

                if repeat_idx is not None:
                    x = x.gather(1, repeat_idx.unsqueeze(-1).expand(-1, -1, self.dim_out))

                if self.indexed_matmul:
                    return self.trans_up(x) + self.indexed_linear(self.indexed_norm(x) if hasattr(self, "indexed_norm") else x, position)
                
                return self.trans_up(x + self.pos_encoding(position))
            
            with torch.no_grad():
                if committed_patch_idx is not None:
                    # EXACT delayed-mask training (the "full fix"): byte t reads the patch the
                    # streaming decoder has COMMITTED by t (gap = 0). down-pooling + trunk stay on
                    # the final `mask` (correct extents, causal); only this byte->patch READ index
                    # is delayed. Base-0 normalize like the cumsum path, and clamp to #patches-1 so
                    # the gather stays in range when the committed count momentarily reaches the
                    # tail. The generation branch (position given) is untouched above.
                    repeat_idx = committed_patch_idx[:, :self.seqlen_in].clone()
                    repeat_idx = repeat_idx - repeat_idx[:, 0].clone().unsqueeze(-1)
                    n_patches = mask[:, :self.seqlen_in].cumsum(1)[:, -1:].clamp(min=1)
                    repeat_idx = repeat_idx.clamp(min=0).minimum(n_patches - 1)
                else:
                    repeat_idx = mask[:, :self.seqlen_in].cumsum(1)
                    repeat_idx = repeat_idx - repeat_idx[:, 0].clone().unsqueeze(-1)
                    if self.patch_read_delay:
                        # Train/gen gap fix (constant-margin approximation): read the patch
                        # `patch_read_delay` BEHIND the byte's own completed patch, matching the
                        # streaming decoder (whose up() runs on the margin-delayed COMMITTED mask).
                        # Affects both the gathered patch and the IndexedMatMul position. Causal by
                        # construction: smaller repeat_idx -> earlier patch (boundary <= byte pos).
                        repeat_idx = (repeat_idx - self.patch_read_delay).clamp(min=0)
                # self.position is a fixed arange(seqlen_in); slice it so a SHORTER sequence
                # works too (the MC scorers pad to a few hundred bytes).  Identical when T == seqlen_in.
                position = (self.position[:repeat_idx.shape[1]]
                            - idx.gather(1, repeat_idx)) % self.max_pos
            
            if hasattr(self, "up_attn_norm"):
                n = self.up_attn_norm(x).gather(1, repeat_idx.unsqueeze(-1).expand(-1, -1, self.dim_out))

            if hasattr(self, "up_norm"):
                x = self.up_norm(x)
            
            x = x.gather(1, repeat_idx.unsqueeze(-1).expand(-1, -1, self.dim_out))

            if self.indexed_matmul:
                return self.trans_up(x) + self.indexed_linear(self.indexed_norm(x) if hasattr(self, "indexed_norm") else x, position)

            return self.trans_up(x + self.pos_encoding(position))
        
        if hasattr(self, "up_norm"):
            x = self.up_norm(x)
        
        if position is None:
            m = mask.gather(1, idx)
            x = m.to(dtype=x.dtype).unsqueeze(-1) * (self.trans_up(x))  # Removing values
        else:
            assert not self.training
            x = self.trans_up(x)
            if repeat_idx is None:
                x = x.gather(1, idx.unsqueeze(-1).expand(-1, -1, self.dim_in))

        h = torch.zeros_like(res)
        h.scatter_(1, idx.unsqueeze(-1).expand(-1, -1, self.dim_in), x)
        
        return h

    def reset_parameters(self):
        in_init_std = (self.dim_in ** (-0.5))
        if hasattr(self, "down_norm"):
            self.down_norm.reset_parameters()
        if hasattr(self.trans_down, "weight"):
            nn.init.trunc_normal_(
                self.trans_down.weight,
                mean=0.0,
                std=in_init_std,
                a=-3 * in_init_std,
                b=3 * in_init_std,
            )
        out_init_std = (self.dim_out ** (-0.5))
        if hasattr(self, "up_norm"):
            self.up_norm.reset_parameters()
        if hasattr(self.trans_up, "weight"):
            nn.init.trunc_normal_(
                self.trans_up.weight,
                mean=0.0,
                std=out_init_std,
                a=-3 * out_init_std,
                b=3 * out_init_std,
            )

        if self.pool_mean_residual:
            self.mean_norm.reset_parameters()
            # zero-init: at step 0 this branch adds nothing to the existing model
            nn.init.zeros_(self.trans_down_mean.weight)

        if hasattr(self, "indexed_linear"):
            self.indexed_linear.reset_parameters()
        if hasattr(self, "indexed_norm"):
            self.indexed_norm.reset_parameters()

        if self.repeat:
            self.position[...] = torch.arange(self.seqlen_in)
            if hasattr(self, "pos_encoding"):
                self.pos_encoding.reset_parameters()

class HierarchicalTransformer(nn.Module):
    def __init__(self, args: HierarchicalArgs):
        super().__init__()
        self.seed = args.seed

        self.dim = args.dimensions[0]
        self.tok_embeddings = torch.nn.Embedding(args.vocab_size, self.dim)

        self.vocab_norm = RMSNorm(self.dim, eps=args.norm_eps)
        # n_future heads share vocab_norm and one Linear whose output is reshaped to
        # [.., n_future, vocab]. For byte models vocab_size is 258, so k=5 costs 1290
        # output features — negligible next to the trunk.
        self.n_future = int(getattr(args, "n_future", 1))
        assert self.n_future >= 1
        self.vocab_size = args.vocab_size
        self.vocab = nn.Linear(self.dim, args.vocab_size * self.n_future, bias=False)

        # BLT-style hash n-gram embeddings (default None => nothing is built and the
        # embedding path below is the original single lookup).
        self.hash_ngram_sizes = list(args.hash_ngram_sizes or [])
        self.hash_ngram_buckets = int(args.hash_ngram_buckets)
        if self.hash_ngram_sizes:
            assert min(self.hash_ngram_sizes) >= 2
            self.hash_ngram_embeddings = nn.ModuleList(
                [nn.Embedding(self.hash_ngram_buckets, self.dim) for _ in self.hash_ngram_sizes]
            )

        self.lambda_level = args.lambda_level
        if self.lambda_level > 0:
            self.level_mask_norm = RMSNorm(self.dim * 2, eps=args.norm_eps)
            self.level_mask = nn.Linear(self.dim * 2, len(args.dimensions), bias=False)
            self.level_mask.forward = torch.compiler.disable(self.level_mask.forward)

        self.adding_residuals = args.residuals or [True] * (len(args.dimensions)-1)

        input_dims = args.dimensions[:-1]
        head_dims = args.head_dims[:-1]
        output_dims = args.dimensions[1:]
        input_seqlens = args.max_seqlens[:-1]
        output_seqlens = args.max_seqlens[1:]
        sliding_windows = args.sliding_windows or [None] * len(args.dimensions)
        self.enc_args = list(
            zip(
                input_dims,
                head_dims,
                output_dims,
                input_seqlens,
                output_seqlens,
                args.layers,
                sliding_windows,
            )
        )

        base_block = asdict(deepcopy(args.block))

        self.pooling_type = args.pooling_type
        self.split_patch_mid = bool(getattr(args, "split_patch_mid", False))
        self.split_patch_offset = int(getattr(args, "split_patch_offset", 0) or 0)

        transition_cls = None
        transition_kwargs = {}
        if args.pooling_type.startswith("simple"):
            transition_cls = SimpleTransition
            transition_kwargs["non_parametric"] = "non_param" in args.pooling_type.lower()
            transition_kwargs["repeat"] = "repeat" in args.pooling_type.lower()
            transition_kwargs["indexed_matmul"] = "indexed_matmul" in args.pooling_type.lower()
            transition_kwargs["patch_read_delay"] = getattr(args, "patch_read_delay", 0)
            transition_kwargs["pool_mean_residual"] = bool(getattr(args, "pool_mean_residual", False))
        else:
            raise ValueError(f"Pooling type {args.pooling_type} not supported")

        self.encoders: List[CausalTransformer] = nn.ModuleList()
        self.decoders: List[CausalTransformer] = nn.ModuleList()
        self.transitions: List[SimpleTransition] = nn.ModuleList()



        for d_i, h_d, d_o, s_i, s_o, l, w in self.enc_args:
            block = CausalTransformerArgs(**base_block)
            block.dim = d_i
            block.head_dim = h_d
            block.n_layers = l
            block.sliding_window = w
            block.max_seqlen = s_i
            block.linear_attn = getattr(args, "linear_attn", None)
            block.linear_attn_layers = getattr(args, "linear_attn_enc", None)
            self.encoders.append(CausalTransformer(block))
            self.transitions.append(
                transition_cls(
                    s_i,
                    s_o,
                    d_i,
                    d_o,
                    h_d,
                    block.rope_theta,
                    block.norm_eps,
                    **transition_kwargs,
                )
            )
            self.decoders.append(CausalTransformer(block))

        tru = CausalTransformerArgs(**base_block)
        tru.dim = args.dimensions[-1]
        tru.head_dim = args.head_dims[-1]
        tru.n_layers = args.layers[-1]
        tru.sliding_window = sliding_windows[-1]
        tru.max_seqlen = args.max_seqlens[-1]
        tru.linear_attn = getattr(args, "linear_attn", None)
        tru.linear_attn_layers = getattr(args, "linear_attn_trunk", None)
        self.trunk = CausalTransformer(tru)
        # self.trunk.rope_embeddings = torch.compiler.disable(self.trunk.rope_embeddings) # When using multiple levels compile bug here

        # MoE: swap the selected layers' FeedForward. Done after the stacks exist so an unset
        # config leaves the dense model untouched.
        self.moe_aux_coef = float(args.moe_aux_coef)
        self.moe_enabled = bool(args.moe_num_experts) and bool(args.moe_enc or args.moe_trunk)
        if self.moe_enabled:
            from apps.aunet.linear_attn import parse_layer_spec
            from lingua.transformer import MoEFeedForward
            def swap(stack, spec):
                for i in parse_layer_spec(spec, len(stack.layers)):
                    ff = stack.layers[i].feed_forward
                    stack.layers[i].feed_forward = MoEFeedForward(
                        dim=ff.dim, hidden_dim=4 * ff.dim,
                        multiple_of=args.block.multiple_of,
                        ffn_dim_multiplier=args.block.ffn_dim_multiplier,
                        n_experts=args.moe_num_experts, top_k=args.moe_top_k,
                        hidden_div=args.moe_hidden_div,
                    )
            for st in list(self.encoders) + list(self.decoders):
                swap(st, args.moe_enc)
            swap(self.trunk, args.moe_trunk)

        if getattr(args.block, "value_residual", False):
            assert not any((args.linear_attn, args.linear_attn_enc, args.linear_attn_trunk)), (
                "value_residual threads v through TransformerBlock; the linear-attention "
                "drop-ins do not take that argument. Pick one."
            )

        self.updater_kind = str(getattr(args, "updater_kind", "") or "")
        if self.updater_kind:
            from apps.aunet.patch_lag import PatchLagUpdater
            assert len(self.encoders) == 1, "the updater is 2-stage only"
            t0 = self.transitions[0]
            self.patch_lag_updater = PatchLagUpdater(
                t0.dim_in, t0.dim_out, kind=self.updater_kind, gate=args.updater_gate,
                use_gread=args.updater_use_gread, use_offset=args.updater_use_offset,
                ctx=args.updater_ctx, d_head=args.updater_d_head, hidden=args.updater_hidden,
                depth=getattr(args, "updater_depth", 1),
                act=str(getattr(args, "updater_act", "lag") or "lag"),
                out_dim=t0.dim_in,          # inject="local": the delta lands in byte space
            )

        self.trunk_loops = max(1, int(getattr(args, "trunk_loops", 1) or 1))
        self._loop_cycle = [int(x) for x in
                            str(getattr(args, "trunk_loops_train", "") or "").replace(" ", "").split(",")
                            if x]
        self._loop_i = 0
        if self.trunk_loops > 1 or self._loop_cycle:
            assert not self.updater_kind and not int(getattr(args, "scratchpad_k", 0)), (
                "looped trunk and the scratchpad/updater both rewrite what a byte reads; pick one."
            )

        self.nb_layers = int(getattr(args, "nb_layers", 0))
        if self.nb_layers:
            from apps.aunet.nonboundary import NonBoundaryTransformer
            assert len(self.encoders) == 1, "T_N is 2-stage only"
            assert args.pooling_type.endswith("indexed_matmul"), "T_N needs the offset index"
            assert not self.updater_kind and not int(getattr(args, "scratchpad_k", 0)), (
                "T_N, the residual updater and the scratchpad all rewrite the same read; pick one."
            )
            t0 = self.transitions[0]
            self.non_boundary = NonBoundaryTransformer(
                d_local=t0.dim_in, d_glob=t0.dim_out, layers=self.nb_layers,
                dim=args.nb_dim, head_dim=args.nb_head_dim, ctx=args.nb_ctx,
                fusion=args.nb_fusion,
                anchor=(getattr(args, "nb_anchor", "") or
                        ("boundary" if args.nb_boundary_cond else "none")),
                multiple_of=args.block.multiple_of,
                ffn_dim_multiplier=args.block.ffn_dim_multiplier,
                qk_norm=args.block.qk_norm, norm_eps=args.norm_eps,
            )

        self.loop_routing = str(getattr(args, "loop_routing", "") or "")
        self.loop_recursion_emb = None
        self.loop_gate = None
        self.loop_kv_mode = "shared_first_recursion"
        self.loop_lora = None
        self.loop_prelude = self.loop_core = 0
        self.loop_sparse = False
        self.loop_router = None
        self.loop_recursion = None
        self.loop_decoder = self.loop_bridge = None
        self.loop_broadcast = True
        self._router_p = self._router_g = self._router_prior = None
        if self.loop_routing:
            from apps.aunet.looped import ROUTINGS, RecursionEmbedding
            assert self.loop_routing in ROUTINGS, (
                f"unknown loop_routing {self.loop_routing!r}; have {sorted(ROUTINGS)}")
            assert len(self.encoders) == 0, (
                "adaptive recursion is the FLAT model only -- use a single-entry `dimensions`")
            assert args.loop_kv_mode in ("shared_first_recursion", "recursion_specific"), (
                f"loop_kv_mode {args.loop_kv_mode!r} is not implemented")
            self.loop_kv_mode = args.loop_kv_mode
            assert not (args.block.value_residual or args.block.dense_former), (
                "value_residual / dense_former rewire what a layer consumes; recursion reuses "
                "recursion 1's k/v. Pick one.")
            assert args.block.attention_type == "mha" and not self.moe_enabled and not args.linear_attn, (
                "recursion is implemented for the plain softmax dense block only")
            assert 1 <= args.loop_non_boundary_depth < args.loop_boundary_depth
            self.loop_non_boundary_depth = int(args.loop_non_boundary_depth)
            self.loop_boundary_depth = int(args.loop_boundary_depth)
            self.loop_period = int(args.loop_period)
            self.loop_target_rate = float(args.loop_target_rate)
            self.loop_log_stats = bool(args.loop_log_stats)
            self.loop_sparse = bool(getattr(args, "loop_sparse", False))
            self.loop_sparse_k = int(round(
                args.max_seqlens[-1] * 0.2179 * float(getattr(args, "loop_sparse_capacity", 2.0))))
            assert not (self.loop_sparse and self.loop_core), "sparse + split loop not implemented"
            assert not (self.loop_sparse and self.loop_lora), "sparse + LoRA not implemented"
            self.loop_prelude = int(getattr(args, "loop_prelude", 0) or 0)
            self.loop_core = int(getattr(args, "loop_core", 0) or 0)
            assert self.loop_prelude + self.loop_core <= args.layers[-1], (
                "prelude + core must fit inside the stack")
            # wk/wv parameter count, captured BEFORE parallelize_model shards the weights into
            # DTensors: flops_per_token() needs it to price a recurrent pass, which skips them.
            self.loop_kv_params = sum(
                l.attention.wk.weight.numel() + l.attention.wv.weight.numel()
                for l in self.trunk.layers
            )
            if args.loop_recursion_embedding:
                self.loop_recursion_emb = RecursionEmbedding(
                    self.loop_boundary_depth, args.dimensions[-1])
            nrec = int(getattr(args, "loop_recursion_layers", 0) or 0)
            if nrec:
                assert self.loop_routing != "learned" or True   # router supplies the mask; fine
                rec = CausalTransformerArgs(**asdict(deepcopy(args.block)))
                rec.dim = args.dimensions[-1]
                rec.head_dim = args.head_dims[-1]
                rec.n_layers = nrec
                rec.sliding_window = sliding_windows[-1]
                rec.max_seqlen = args.max_seqlens[-1]
                self.loop_recursion = CausalTransformer(rec)
                self.loop_recursion_layers = nrec
                ndec = int(getattr(args, "loop_decoder_layers", 0) or 0)
                if ndec:
                    dec = CausalTransformerArgs(**asdict(deepcopy(args.block)))
                    dec.dim = args.dimensions[-1]
                    dec.head_dim = args.head_dims[-1]
                    dec.n_layers = ndec
                    dec.sliding_window = sliding_windows[-1]
                    dec.max_seqlen = args.max_seqlens[-1]
                    self.loop_decoder = CausalTransformer(dec)
                    # projects the broadcast boundary vector into byte space, added beside the
                    # encoder's own output so the decoder receives both
                    self.loop_bridge = nn.Linear(args.dimensions[-1], args.dimensions[-1], bias=False)
                    self.loop_broadcast = bool(getattr(args, "loop_broadcast", True))
            if self.loop_routing == "learned":
                from apps.aunet.looped import Router
                assert not self.loop_sparse, "sparse + learned router not implemented"
                self.loop_router = Router(args.dimensions[-1],
                                          target=args.loop_router_target,
                                          tau=args.loop_router_tau,
                                          norm_eps=args.norm_eps,
                                          mode=getattr(args, "loop_router_mode", "topk"))
                self.loop_router_budget = float(args.loop_router_budget)
                self.loop_router_bce = float(args.loop_router_bce)
            rank = int(getattr(args, "loop_lora_rank", 0) or 0)
            if rank:
                from apps.aunet.looped import RecursionLoRA
                self.loop_lora = RecursionLoRA(
                    self.trunk, self.loop_boundary_depth, rank,
                    targets=tuple(t.strip() for t in args.loop_lora_targets.split(",") if t.strip()))
            gate_kind = str(getattr(args, "loop_residual_gate", "") or "")
            if gate_kind:
                from apps.aunet.looped import RecursionGate
                self.loop_gate = RecursionGate(
                    gate_kind, self.loop_boundary_depth, args.dimensions[-1],
                    n_layers=args.layers[-1])

        self.scratchpad_k = int(getattr(args, "scratchpad_k", 0))
        self.scratchpad_shift = float(getattr(args, "scratchpad_shift", 1.0))
        if self.scratchpad_k:
            assert len(self.encoders) == 1, "scratchpad is 2-stage only"
            assert args.pooling_type.endswith("indexed_matmul"), "scratchpad needs the offset index"

        self.num_params = [get_num_params(e) for e in self.encoders]
        self.num_params += [get_num_params(self.trunk)]

        cr_args = getattr(args, "coding_rate", None)
        self.coding_rate = (
            CodingRateChunker(cr_args, d_local=args.dimensions[0])
            if cr_args is not None and cr_args.enabled
            else None
        )
        if self.coding_rate is not None:
            assert len(self.encoders) == 1, (
                "coding_rate chunking currently supports single-level (2-stage) hierarchies"
            )

    def forward(
        self,
        token_values: torch.Tensor,  # bsz, seqlen
        level_mask: torch.Tensor,  # bsz, seqlen
        target: torch.Tensor,  # bsz, seqlen, n_future
        target_level_mask: torch.Tensor,  # bsz, seqlen
        committed_patch_idx: Optional[torch.Tensor] = None,  # bsz, seqlen (delayed-mask training)
        return_logits: bool = False,  # eval: return per-position logits (for committed-mask scoring)
        attn_impl: str = "fmha",  # "fmha" (train, B200 via compile) | "sdpa" (portable eager eval)
        labels_region_mask: Optional[torch.Tensor] = None,  # bsz, seqlen: 1 = predicted byte is in the
        # hybrid DECODE region. Opt-in (default None => hot path unchanged). When given, the decode-only
        # CE is stashed on self._decode_ce so train.py can log the leak-free decode-part BPB during training.
    ):
        x = self.embed_bytes(token_values)

        enc0_out = None
        if self.coding_rate is not None:
            # Coding-rate chunking: boundaries come from the FIRST encoder's hidden states
            # (model-side), so run that encoder up front, derive level_mask, and reuse its
            # output in the loop below (single-level hierarchy, asserted in __init__).
            enc0_out = self.encoders[0](x, attn_impl=attn_impl)
            level_mask = self.coding_rate(enc0_out, nb_levels=len(self.encoders))

        # BEFORE get_pool_mask: `force_first=True` writes level_mask[:, 0] in place, which on a
        # flat (zero-encoder) config would silently clear the routing signal at position 0.
        loop_boundary = None
        loop_prior = None
        if self.loop_routing == "learned":
            # the router decides; level_mask is kept only as an optional BCE target
            loop_prior = (level_mask > 0)
        elif self.loop_routing:
            from apps.aunet.looped import routing_mask
            loop_boundary = routing_mask(self.loop_routing, level_mask,
                                         period=self.loop_period,
                                         target_rate=self.loop_target_rate)

        masks, _, nb_toks = self.get_pool_mask(level_mask, [e.max_seqlen for e in self.encoders] + [self.trunk.max_seqlen], return_idcs=False, force_first=True)

        residuals = []

        aux_out = [] if self.moe_enabled else None

        it = zip(self.encoders, self.transitions, masks)
        for i, (encoder, trans, mask) in enumerate(it):
            x = enc0_out if (i == 0 and enc0_out is not None) else encoder(x, attn_impl=attn_impl, aux_out=aux_out)
            residuals.append(x)
            x = trans.down(x, mask, encoder.rope_embeddings.freqs_cis)

        if self.loop_routing:
            from apps.aunet.looped import (looped_forward, looped_forward_sparse,
                                           split_forward)
            if self.loop_recursion is not None:
                # Depth 2 is its OWN stack, not a re-run of the trunk. Lands in `x` and falls
                # through to the shared logits/loss tail like every other path.
                from apps.aunet.looped import (dedicated_forward,
                                               dedicated_decoder_forward)
                if self.loop_decoder is not None:
                    x, _ = dedicated_decoder_forward(
                        self.trunk, self.loop_recursion, self.loop_decoder, self.loop_bridge,
                        x, loop_boundary, attn_impl=attn_impl, aux_out=aux_out,
                        broadcast=self.loop_broadcast)
                else:
                    x, _ = dedicated_forward(self.trunk, self.loop_recursion, x, loop_boundary,
                                             attn_impl=attn_impl, aux_out=aux_out)
                if self.loop_log_stats:
                    nb_toks = nb_toks + [loop_boundary.sum(),
                                         torch.tensor(loop_boundary.numel(), device=x.device)]
            elif self.loop_core:
                # Only the CORE loops; prelude and coda run once. A flat model has no decoder
                # after the stack, so this lands in `x` and falls through to the SAME logits/loss
                # tail as every other path -- duplicating that tail here would be one more place
                # for the loss to quietly diverge from the rest of the model.
                x, _ = split_forward(
                    self.trunk, x, loop_boundary, self.loop_prelude, self.loop_core,
                    self.loop_boundary_depth, attn_impl=attn_impl, aux_out=aux_out,
                    gate=self.loop_gate,
                )
                if self.loop_log_stats:
                    nb_toks = nb_toks + [loop_boundary.sum(),
                                         torch.tensor(loop_boundary.numel(), device=x.device)]
            else:
                fwd = looped_forward_sparse if self.loop_sparse else looped_forward
                router_out = {} if self.loop_router is not None else None
                x, _ = fwd(
                    self.trunk, x, loop_boundary,
                    self.loop_non_boundary_depth, self.loop_boundary_depth,
                    attn_impl=attn_impl, aux_out=aux_out, recursion_emb=self.loop_recursion_emb,
                    gate=self.loop_gate,
                    **(dict(capacity=self.loop_sparse_k) if self.loop_sparse
                       else dict(kv_mode=self.loop_kv_mode, lora=self.loop_lora,
                                 router=self.loop_router, router_out=router_out)),
                )
                if router_out:
                    loop_boundary = router_out["hard"]          # what the router actually chose
                    self._router_p = router_out["p"]
                    self._router_g = router_out["g"]
                    self._router_prior = loop_prior
                if self.loop_log_stats:
                    # train.py logs these as nb_toks/enc_0 and nb_toks/enc_1: depth-`boundary_depth`
                    # byte positions, and byte positions in total. Their ratio is the empirical
                    # boundary rate the FLOPs accounting in looped.py needs -- the plan's 12.5%
                    # does NOT hold here (llama3 root_greedy on DCLM runs ~4.7 B/patch => ~0.21).
                    nb_toks = nb_toks + [loop_boundary.sum(),
                                         torch.tensor(loop_boundary.numel(), device=x.device)]
        elif self.nb_layers:
            x = self._nonboundary_trunk_and_up(x, residuals[0], masks[0], attn_impl, aux_out)
        elif self.scratchpad_k:
            x = self._scratchpad_trunk_and_up(x, residuals[0], masks[0], attn_impl, aux_out)
        elif self.updater_kind:
            x = self._updater_trunk_and_up(x, residuals[0], masks[0], attn_impl, aux_out)
        else:
            x = self._run_trunk(x, attn_impl, aux_out)

            it = list(
                zip(
                    self.decoders,
                    self.transitions,
                    residuals,
                    self.adding_residuals,
                    masks
                )
            )
            it = it[::-1]
            for decoder, trans, res, add_res, mask in it:
                x = trans.up(x, res, mask, decoder.rope_embeddings.freqs_cis,
                             committed_patch_idx=committed_patch_idx)
                if add_res:
                    x = res + x
                x = decoder(x, attn_impl=attn_impl, aux_out=aux_out)

        logits = self.vocab(self.vocab_norm(x))
        if self.n_future > 1:
            # [bsz, seqlen, n_future*vocab] -> [bsz, seqlen, n_future, vocab]
            logits = logits.unflatten(-1, (self.n_future, self.vocab_size))
        if return_logits:
            # EVAL/scoring path: always the NEXT-byte head only, so BPB and loglikelihood stay a
            # plain 1-byte likelihood and stay comparable with every n_future=1 checkpoint.
            return logits[..., 0, :] if self.n_future > 1 else logits
        # target is [bsz, seqlen] for k=1 and [bsz, seqlen, k] for k>1; cross_entropy flattens
        # logits to [-1, vocab] and target to [-1], so the two line up either way and the loss
        # is the mean CE over all k heads.
        loss = cross_entropy(logits, target)
        if aux_out:
            # load balancing: keeps the router from collapsing onto one expert
            loss = loss + self.moe_aux_coef * torch.stack(aux_out).mean().to(loss.dtype)

        if self.loop_router is not None and getattr(self, "_router_p", None) is not None:
            # Log the PURE LM loss before the auxiliaries are folded in. train.py records this
            # function's first return value as both `ce/out` and `loss/out`, so adding the router
            # terms to it silently contaminated the BPB of every supervised-router arm.
            if self.loop_log_stats:
                nb_toks = nb_toks + [loss.detach() * 1000, torch.tensor(1000, device=loss.device)]
            p = self._router_p
            if self.loop_router_budget:
                # on the STRAIGHT-THROUGH variable: its value is the hard routed fraction (what
                # costs FLOPs), its gradient is p's. Budgeting p alone left the hard rate at 7%.
                loss = loss + self.loop_router_budget * (
                    self._router_g.mean() - self.loop_router.target) ** 2
            if self.loop_router_bce and self._router_prior is not None:
                loss = loss + self.loop_router_bce * torch.nn.functional.binary_cross_entropy(
                    p.clamp(1e-6, 1 - 1e-6), self._router_prior.to(p.dtype))
            self._router_p = self._router_g = self._router_prior = None

        # Opt-in: decode-region-only CE (leak-free decode-part BPB tracking for hybrid training).
        # Returned (not stashed on self) so it is captured by the compiled graph rather than being
        # dropped as a side-effect under torch.compile. Default (labels_region_mask=None) -> None,
        # so the default path is byte-identical and the extra return slot is simply None.
        decode_ce = None
        if labels_region_mask is not None:
            per_byte = cross_entropy(logits, target, reduction="none")  # [bsz*seqlen*n_future]
            rm = labels_region_mask.float()
            while rm.dim() < target.dim():
                rm = rm.unsqueeze(-1)
            rm = rm.expand_as(target).reshape(-1)
            denom = rm.sum().clamp(min=1.0)
            decode_ce = (per_byte * rm).sum() / denom

        mask_loss = None
        mask_logits = self._level_mask_logits(x, target)
        if mask_logits is not None:
            mask_loss = cross_entropy(mask_logits, target_level_mask)

        return loss, mask_loss, nb_toks, decode_ce

    def _run_trunk(self, x, attn_impl, aux_out):
        """Apply the trunk stack `n` times with shared weights.

        During training `n` cycles over `trunk_loops_train` so one checkpoint is usable at every
        depth in that list; at eval it is the fixed `trunk_loops`, which the sweep overrides.
        """
        n = self.trunk_loops
        if self.training and self._loop_cycle:
            n = self._loop_cycle[self._loop_i % len(self._loop_cycle)]
            self._loop_i += 1
        for _ in range(n):
            x = self.trunk(x, attn_impl=attn_impl, aux_out=aux_out)
        return x

    def _nonboundary_trunk_and_up(self, patch_in, res, mask, attn_impl, aux_out):
        """Ordinary trunk, then T_N refreshes the global read at non-boundary bytes.

        The global path is untouched: the trunk still runs on one entry per patch and nothing T_N
        produces is fed back into it, so `KV_B` is bit-for-bit the baseline's.  Only what a byte at
        offset >= 1 reads on the way down changes.
        """
        trans, dec = self.transitions[0], self.decoders[0]
        S = min(trans.seqlen_in, mask.shape[1])
        repeat_idx = mask[:, :S].cumsum(1)
        repeat_idx = repeat_idx - repeat_idx[:, 0].clone().unsqueeze(-1)
        idx = trans.idx
        patch_offset = torch.arange(S, device=res.device) - idx.gather(1, repeat_idx)

        glob = self.trunk(patch_in, attn_impl=attn_impl, aux_out=aux_out)
        g_read = glob.gather(1, repeat_idx.unsqueeze(-1).expand(-1, -1, glob.shape[-1]))

        g_read = self.non_boundary(g_read, res, idx, repeat_idx, patch_offset, idx.shape[1])

        h = trans.up_norm(g_read)
        h = trans.trans_up(h) + trans.indexed_linear(h, patch_offset % trans.max_pos)
        if self.adding_residuals[0]:
            h = res + h
        return dec(h, attn_impl=attn_impl, aux_out=aux_out)

    def _updater_trunk_and_up(self, patch_in, res, mask, attn_impl, aux_out):
        """Ordinary trunk, then a trained head adds a correction after the up-projection.

        Nothing about the global path changes -- the trunk runs exactly as it always does, and the
        head reads only what a streaming decoder already has at byte t (the patch vector it is
        reading, the bytes of the current patch so far, and how far into the patch it is).  The
        head is zero-initialised, so at step 0 this is the ordinary model and the correction is
        something the two learn together rather than a graft onto a finished one.
        """
        trans, dec = self.transitions[0], self.decoders[0]
        S = min(trans.seqlen_in, mask.shape[1])
        repeat_idx = mask[:, :S].cumsum(1)
        repeat_idx = repeat_idx - repeat_idx[:, 0].clone().unsqueeze(-1)
        patch_offset = (torch.arange(S, device=res.device)
                        - trans.idx.gather(1, repeat_idx))

        glob = self.trunk(patch_in, attn_impl=attn_impl, aux_out=aux_out)
        g_read = glob.gather(1, repeat_idx.unsqueeze(-1).expand(-1, -1, glob.shape[-1]))

        h = trans.up_norm(g_read)
        h = trans.trans_up(h) + trans.indexed_linear(h, patch_offset % trans.max_pos)
        upd, _ = self.patch_lag_updater(g_read, res, patch_offset)
        h = h + upd
        if self.adding_residuals[0]:
            h = res + h
        return dec(h, attn_impl=attn_impl, aux_out=aux_out)

    def _scratchpad_trunk_and_up(self, patch_in, res, mask, attn_impl, aux_out):
        """Trunk + up-projection + local decoder, with a transient scratch entry per patch.

        The trunk runs ONCE, on an interleaved sequence [std_0, scr_0, std_1, scr_1, ...] where
        `scr_j` is patch j re-pooled at `start_j + k`.  An explicit attention mask does the rest:

          std_j  attends to std_i, i <= j                     (exactly the ordinary sequence)
          scr_j  attends to std_i, i <= j, and to itself      (the patch's own entry + scratch)
          nothing ever attends to a scr entry

        so the standard stream is bit-for-bit what it would be without the scratch entries, and
        each scratch entry is dropped the moment its patch ends.  Going through `self.trunk(...)`
        rather than looping over its layers matters under FSDP: the all-gather hooks live on the
        wrapped module, so a hand-rolled loop over `layer.attention_norm` sees sharded DTensors.

        RoPE: `scr_j` sits at position `j + scratchpad_shift`.  Fractional shifts are reached by
        swapping in a table evaluated at those positions -- freqs_cis is a plain buffer, not a
        parameter, so this is FSDP-safe.
        """
        from apps.aunet.patch_lag import freqs_at

        trans, dec = self.transitions[0], self.decoders[0]
        k = self.scratchpad_k
        S = min(trans.seqlen_in, mask.shape[1])
        T = res.shape[1]
        dev = res.device

        repeat_idx = mask[:, :S].cumsum(1)
        repeat_idx = repeat_idx - repeat_idx[:, 0].clone().unsqueeze(-1)
        idx = trans.idx
        patch_offset = torch.arange(S, device=dev) - idx.gather(1, repeat_idx)
        P = int(mask[:, :S].sum(1).max().clamp(min=1).item())

        alt = res.gather(1, (idx[:, :P] + k).clamp(max=T - 1).unsqueeze(-1)
                         .expand(-1, -1, trans.dim_in))
        p_scr = trans.trans_down(trans.down_norm(alt))
        inter = torch.stack([patch_in[:, :P], p_scr], dim=2).flatten(1, 2)   # [B, 2P, d]

        ar = torch.arange(P, device=dev)
        j_of = ar.repeat_interleave(2)                       # slot -> its patch
        is_scr = (torch.arange(2 * P, device=dev) % 2) == 1
        # std_j sees std_{i<=j}; scr_j sees std_{i<=j} and itself; nobody sees a scr but itself
        m = (j_of[None, :] <= j_of[:, None]) & ~is_scr[None, :]
        m = m | torch.eye(2 * P, dtype=torch.bool, device=dev)
        m = m & ~(is_scr[:, None] & ~is_scr[None, :] & (j_of[None, :] > j_of[:, None]))

        pos = j_of.float() + is_scr.float() * self.scratchpad_shift
        rope = self.trunk.rope_embeddings
        saved = rope.freqs_cis
        try:
            rope.freqs_cis = freqs_at(self.trunk, pos).to(saved.dtype)
            out = self.trunk(inter, tok_idx=torch.arange(2 * P, device=dev),
                             mask=m[None, None], attn_impl="sdpa", aux_out=aux_out)
        finally:
            rope.freqs_cis = saved

        g_std, g_scr = out[:, 0::2], out[:, 1::2]
        if P < patch_in.shape[1]:
            tail = patch_in[:, P:] * 0
            g_std = torch.cat([g_std, tail], 1)
            g_scr = torch.cat([g_scr, tail], 1)
        gather = lambda g: g.gather(1, repeat_idx.unsqueeze(-1).expand(-1, -1, g.shape[-1]))
        g_byte = torch.where((patch_offset >= k).unsqueeze(-1), gather(g_scr), gather(g_std))

        h = trans.up_norm(g_byte)
        h = trans.trans_up(h) + trans.indexed_linear(h, patch_offset % trans.max_pos)
        if self.adding_residuals[0]:
            h = res + h
        return dec(h, attn_impl=attn_impl, aux_out=aux_out)

    def embed_bytes(self, token_values: torch.Tensor, context: Optional[torch.Tensor] = None
                    ) -> torch.Tensor:
        """Byte embedding + BLT hash n-gram embeddings — THE one place bytes become vectors.

        `apps/aunet/generate.py` re-implements the forward pass for its cached prefill/decode
        path, so it must call THIS, not `tok_embeddings`. It used to call `tok_embeddings`
        directly, which silently dropped every n-gram vector at eval time: the model was trained
        on `byte + sum(n-gram)` and scored on `byte` alone. Nothing errored — held-out NLL just
        came out 4x worse than a sibling run and the cloze tasks sat exactly at chance.

        `context`, when given, is the (n_max-1) bytes that PRECEDE `token_values` — needed by
        incremental decoding, where each step only sees the token it is about to embed and the
        n-gram would otherwise be hashed against zero padding.
        """
        x = self.tok_embeddings(token_values)
        if not self.hash_ngram_sizes:
            return x
        if context is None:
            ids = token_values
            take = slice(None)
        else:
            ids = torch.cat([context, token_values], dim=1)
            take = slice(context.shape[1], None)
        for n, emb in zip(self.hash_ngram_sizes, self.hash_ngram_embeddings):
            x = x + emb(self._ngram_hash(ids, n)[:, take])
        return x

    @property
    def hash_ngram_context(self) -> int:
        """How many preceding bytes `embed_bytes` needs to be exact. 0 when the feature is off."""
        return (max(self.hash_ngram_sizes) - 1) if self.hash_ngram_sizes else 0

    def _ngram_hash(self, ids: torch.Tensor, n: int) -> torch.Tensor:
        """Rolling polynomial hash of the n bytes ending at each position -> bucket id.

        Position t hashes ids[t-n+1 .. t]; positions before the start are zero-padded, so the
        map is a pure function of the PAST — no future byte enters, which is the same causality
        rule the boundary code lives by. Arithmetic is kept under 2**61 by reducing modulo a
        Mersenne prime each step, so int64 never overflows.
        """
        MOD = (1 << 61) - 1
        BASE = 257
        h = torch.zeros_like(ids)
        for j in range(n - 1, -1, -1):
            # shift right by j: position t sees ids[t-j] (0 for t < j)
            shifted = torch.nn.functional.pad(ids, (j, 0))[:, : ids.shape[1]] if j else ids
            h = (h * BASE + (shifted.to(torch.int64) + 1)) % MOD
        return (h % self.hash_ngram_buckets).to(torch.long)

    def _level_mask_logits(self, features: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logits = None
        if self.lambda_level > 0:
            # auxiliary level-mask head conditions on the NEXT byte only
            tgt1 = target[..., 0] if target.dim() > 2 else target
            target_emb = torch.cat([features, self.tok_embeddings(tgt1)], dim=-1)
            logits = self.level_mask(self.level_mask_norm(target_emb))

        return logits
    
    @torch.no_grad()
    def get_pool_mask(self, level_mask: torch.Tensor, max_seqlen: Optional[List[int]] = None, return_idcs: bool = True, force_first: bool = False) -> List[torch.Tensor]:
        nb_levels = len(self.encoders)
        if self.split_patch_mid:
            level_mask = self._split_mid(level_mask, nb_levels)
        if self.split_patch_offset > 0:
            level_mask = self._split_offset(level_mask, nb_levels, self.split_patch_offset)
        pool_mask = []
        pool_mask_idcs = []
        nb_toks = []
        remaining = torch.ones_like(level_mask, dtype=torch.bool)
        if force_first:
            level_mask[:, 0] = nb_levels
        for i in range(nb_levels):
            mask = level_mask > i

            if max_seqlen is not None:
                mask.masked_fill_((mask.cumsum(1) > max_seqlen[i+1]), False)
            next_remaining = mask & remaining
            
            _fix_allocation_mask = torch.zeros_like(mask)
            beg_mask = (torch.arange(mask.size(1), device=mask.device).unsqueeze(0).expand(mask.size(0), -1) < remaining.sum(1).unsqueeze(1))
            _fix_allocation_mask[beg_mask] = mask[remaining]
            mask = _fix_allocation_mask

            nb_toks.append(mask.sum())
            pool_mask.append(mask)
            if return_idcs:
                pool_mask_idcs.append(mask.nonzero(as_tuple=True)[1])

            remaining = next_remaining
        return pool_mask, pool_mask_idcs, nb_toks

    def _split_mid(self, level_mask, nb_levels):
        """Adds one more boundary at the midpoint of each patch, giving 2 trunk slots per patch.

        Realizes the `pool_k2` condition of ib_compression.md §7.3 on the training side: that measurement
        assigned the middle byte and the last byte of a patch to the first/second half, which is the same as
        cutting the patch at its midpoint. **No existing boundary is removed**: it is only a refinement,
        unlike changing the segmentation itself (a change the despace axis is sensitive to).

        Splits only the boundaries of the last level (the only level in 2-stage). If the midpoint is already a boundary nothing
        happens, and a length-1 patch has start == end so the midpoint is itself; this is safe.
        """
        top = level_mask >= nb_levels if nb_levels > 1 else level_mask > 0
        B, S = level_mask.shape
        pos = torch.arange(S, device=level_mask.device).unsqueeze(0).expand(B, -1)
        NEG = torch.full_like(pos, -1)
        # start of the patch containing byte t = previous boundary + 1
        last_end = torch.cummax(torch.where(top, pos, NEG), dim=1).values
        start = torch.cat([torch.zeros_like(last_end[:, :1]), last_end[:, :-1] + 1], 1)
        # end of the patch containing byte t = first boundary at or after t
        BIG = torch.full_like(pos, S)
        nxt = torch.flip(torch.cummin(torch.flip(torch.where(top, pos, BIG), [1]), dim=1).values, [1])
        mid = (start + nxt.clamp(max=S - 1)) // 2
        new = top | (pos == mid)
        out = level_mask.clone()
        out[new & (level_mask == 0)] = 1 if nb_levels == 1 else nb_levels
        return out

    def _split_offset(self, level_mask, nb_levels, c):
        """Adds a boundary at patch start + c: the leak-free version of _split_mid.

        The position is "previous boundary + c", so no future bytes are needed. If the patch length is <= c,
        start+c is already inside the next patch, and placing a boundary there is still a position determined
        only by the past, so it is causal. Perturbation probe: base 0.00% / mid 44.21% / off2 0.00%.
        """
        top = level_mask >= nb_levels if nb_levels > 1 else level_mask > 0
        shifted = torch.zeros_like(top)
        shifted[:, c:] = top[:, :-c]
        out = level_mask.clone()
        out[shifted & (level_mask == 0)] = 1 if nb_levels == 1 else nb_levels
        return out

    def flops_per_token(self):
        if not self.encoders:
            # Flat (single-stack) model: the trunk IS the model, and it runs at byte resolution.
            flops = self.trunk.flops_per_token()
            if self.loop_routing:
                # DENSE TRAINING cost. Recursions 2..D are computed at EVERY position (the routing
                # mask is applied to the output, not to the kernel). Under shared KV each extra
                # pass reuses recursion 1's k/v and skips wk/wv; under recursion_specific it pays
                # for them like any other pass. The ADAPTIVE INFERENCE cost is a different number
                # and lives in apps/aunet/looped.py:flops_report -- and note it only EXISTS under
                # shared KV, see kv_bytes_per_token(). Plan section 3 asks for both, separately.
                extra = flops if self.loop_kv_mode == "recursion_specific" \
                    else flops - 6 * self.loop_kv_params
                flops += (self.loop_boundary_depth - 1) * extra
            return flops
        flops = 0
        init_seqlen = self.encoders[0].max_seqlen
        for enc, dec in zip(self.encoders, self.decoders):
            flops += enc.max_seqlen / init_seqlen * enc.flops_per_token()
            flops += enc.max_seqlen / init_seqlen * dec.flops_per_token()
        flops += self.trunk.max_seqlen / init_seqlen * self.trunk.flops_per_token()
        return flops

    def reset_parameters(self, init_std=None):
        init_std = init_std or (self.dim ** (-0.5))
        nn.init.trunc_normal_(
            self.tok_embeddings.weight,
            mean=0.0,
            std=init_std,
            a=-3 * init_std,
            b=3 * init_std,
        )
        self.vocab_norm.reset_parameters()
        nn.init.trunc_normal_(
            self.vocab.weight,
            mean=0.0,
            std=init_std,
            a=-3 * init_std,
            b=3 * init_std,
        )

        if self.hash_ngram_sizes:
            # same init as the byte embedding: the sum of the byte vector and the n-gram vectors
            # is what feeds encoder 0, so they should start on the same scale.
            for emb in self.hash_ngram_embeddings:
                nn.init.trunc_normal_(
                    emb.weight, mean=0.0, std=init_std, a=-3 * init_std, b=3 * init_std,
                )

        for lin in self.transitions:
            lin.reset_parameters()

    def init_weights(self):
        self.reset_parameters()
        if self.updater_kind:
            self.patch_lag_updater.init_weights()
        for encoder in self.encoders:
            encoder.init_weights()
        for decoder in self.decoders:
            decoder.init_weights()
        self.trunk.init_weights()
        if self.loop_recursion is not None:
            self.loop_recursion.init_weights()
        if self.loop_decoder is not None:
            self.loop_decoder.init_weights()
            nn.init.trunc_normal_(self.loop_bridge.weight, std=self.dim ** -0.5, a=-3, b=3)
        # LAST, deliberately: every backbone module draws from the RNG in the same order whether or
        # not T_N is on, so the `nb_layers=0` baseline and every T_N arm start from *identical*
        # backbone weights.  test_nonboundary.py checks the two are the same model at step 0.
        if self.nb_layers:
            self.non_boundary.init_weights()
        if self.loop_recursion_emb is not None:
            self.loop_recursion_emb.init_weights()
        if self.loop_gate is not None:
            self.loop_gate.init_weights()
        if self.loop_lora is not None:
            self.loop_lora.init_weights()
        if self.loop_router is not None:
            self.loop_router.init_weights()

def get_no_recompute_ops():
    return None

def build_fsdp_grouping_plan(model_args: HierarchicalArgs):
    group_plan: List[Tuple[int, bool]] = []

    for k, l in enumerate(model_args.layers[:-1]):
        for i in range(l):
            group_plan.append((f"encoders.{k}.layers.{i}", False))
            group_plan.append((f"decoders.{k}.layers.{i}", False))

    # Grouping by layers
    for i in range(model_args.layers[-1]):
        group_plan.append((f"trunk.layers.{i}", False))

    for i in range(int(getattr(model_args, "nb_layers", 0))):
        group_plan.append((f"non_boundary.layers.{i}", False))

    return group_plan