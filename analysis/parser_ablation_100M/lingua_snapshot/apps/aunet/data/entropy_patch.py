"""Entropy-based patch boundaries for AU-Net / BPEByte (BLT, arXiv:2412.09871).

A NEW boundary scheme (`bpe_online_mode: entropy`) that sits beside the byte-trie schemes in
byte_trie.py. Instead of a BPE trie, a small CAUSAL byte-level LM (the "entropy model") scores the
next-byte entropy H(x_t) of every byte, and a patch boundary opens where entropy spikes (BLT eq. 1):

    H(x_t) = - sum_v p_e(x_t = v | x_{<t}) log p_e(x_t = v | x_{<t})          (nats; max = ln|V|)

    global rule:     start a new patch at t  iff  H(x_t)              > theta_g
    monotonic rule:  start a new patch at t  iff  H(x_t) - H(x_{t-1}) > theta_r     (BLT sec 2.3,
                     the verbatim "Approx. Monotonic Constraint" equation; adjacent-byte difference,
                     interpreted as breaking the approximately-monotone in-patch entropy decay).

Because H(x_t) is a function of the prefix x_{<t} only, the segmentation is incremental/causal
(BLT sec 2.4: f_p(x_{<i}) = f_p(x)_{<i}) -- the SAME leak-free property that makes root_greedy honest
(see BPEByte_root_greedy_method.md). A high-entropy byte is the FIRST byte of its new patch, so the
boundary is a patch START == "root" placement: predicting byte e reads repeat_idx[e-1], which excludes
the e-boundary -> structurally leak-free, no model change needed (hierarchical.py reads level_mask).

TRAIN==GENERATE parity (the load-bearing guarantee). The batch path (EntropyModel.entropies, used by
the dataloader) and the streaming path (EntropyIncrementalParser, used at generation) compute the
SAME H(x_t) by construction:
  * both reset the LM context at '\n' when newline_reset is on (BLT sec 4.4 drift guard);
  * within a context segment both feed [BOS] + a bounded window that contains >= sliding_window real
    bytes of left context for the scored byte. RoPE is relative-position invariant, so a uniform
    position shift between the (long) batch forward and the (short) streaming window does not change
    the scored byte's logits as long as the same content fills its sliding attention window. The
    batch chunker keeps overlap >= sliding_window so the kept region never sees the chunk's fresh BOS.
Entropy inference runs in fp32 (the model is tiny) so a near-threshold boundary cannot flip between a
short and a long forward.

This module is split so the pure boundary logic (numpy only) imports without torch; the EntropyModel
wrapper imports torch lazily and is built fork-safely on CPU by default (the dataloader runs in forked
workers; re-initialising CUDA there would crash -- see #4 in review_blt.md). Plan:
../../../../plan_entropy_patching.md.
"""
from typing import List, Optional, Sequence
import logging

import numpy as np

logger = logging.getLogger(__name__)

BYTE_BOS = 256  # lingua ByteTokenizer convention (tokenizer.py:50-52): BOS 256, EOS 257, vocab 258
BYTE_EOS = 257
NEWLINE = 10


# --------------------------------------------------------------------------- #
# 1. Pure boundary rules (numpy only, no torch) -- the testable core.          #
# --------------------------------------------------------------------------- #
def entropy_patch_starts(entropies: Sequence[float], rule: str, theta: float) -> List[int]:
    """Patch-START byte indices in [1, n) given per-byte entropies H(x_t).

    Returns the INTERNAL patch starts only (t >= 1). Index 0 is always the first patch start and is
    forced separately by online_levels_mask (level_mask[0] = 1), exactly like the trie schemes whose
    boundaries() never emits position 0 either. Placement is "root" (a start == next-patch first byte).
    """
    H = np.asarray(entropies, dtype=np.float64)
    n = H.shape[0]
    if n <= 1:
        return []
    if rule == "global":
        hit = H[1:] > theta
    elif rule == "monotonic":
        hit = (H[1:] - H[:-1]) > theta  # H(x_t) - H(x_{t-1}); BLT Approx. Monotonic Constraint
    else:
        raise ValueError(f"unknown entropy rule={rule!r} (expected 'global' or 'monotonic')")
    return (np.nonzero(hit)[0] + 1).tolist()  # +1: hit index i corresponds to byte t = i+1


def _rule_values(H: np.ndarray, rule: str) -> np.ndarray:
    """The per-position scalar a boundary opens on: H(x_t) for global, H(x_t)-H(x_{t-1}) for monotonic.
    Length n-1 (t in [1, n)); these are exactly the values theta is compared against."""
    if rule == "global":
        return H[1:]
    if rule == "monotonic":
        return H[1:] - H[:-1]
    raise ValueError(f"unknown entropy rule={rule!r}")


def bytes_per_patch(num_bytes: int, num_starts: int) -> float:
    """Average patch size given #internal starts. #patches = num_starts + 1 (the first patch)."""
    if num_bytes <= 0:
        return 0.0
    return num_bytes / (num_starts + 1)


def calibrate_theta(entropy_list: Sequence[Sequence[float]], rule: str, target_bps: float) -> float:
    """theta achieving `target_bps` average bytes/patch over a corpus of per-seq entropies.

    bytes/patch is a STEP function of theta (it only changes as theta crosses an actual rule value),
    so instead of bisecting a continuous range we evaluate at the candidate thresholds -- the sorted
    unique rule values themselves -- and pick the one whose achieved bytes/patch is closest to target.
    This lands on an achievable operating point and cannot stall on a plateau (review #9)."""
    seqs = [np.asarray(e, dtype=np.float64) for e in entropy_list if len(e) > 0]
    total_bytes = sum(int(s.shape[0]) for s in seqs)
    assert total_bytes > 0, "empty calibration corpus"
    vals = np.concatenate([_rule_values(s, rule) for s in seqs if s.shape[0] > 1])
    if vals.size == 0:
        return 0.0
    # #starts when theta = v is the count of rule values STRICTLY > v. Sorting the candidate thetas,
    # bytes/patch is monotone non-decreasing in theta, so binary-search for the target crossing.
    cand = np.unique(vals)
    sv = np.sort(vals)

    def bps_at(theta: float) -> float:
        starts = int(vals.size - np.searchsorted(sv, theta, side="right"))
        return bytes_per_patch(total_bytes, starts)

    # pick the candidate (and the midpoints just above each) minimising |bps - target|
    best_theta, best_err = cand[0], float("inf")
    for v in cand:
        for theta in (v, v + 1e-9):
            err: float = abs(bps_at(theta) - target_bps)
            if err < best_err:
                best_theta, best_err = float(theta), err
    logger.info(f"calibrate_theta: rule={rule} target_bps={target_bps:.3f} -> theta={best_theta:.4f} "
                f"(achieved {bps_at(best_theta):.3f} B/patch over {total_bytes} bytes, "
                f"{vals.size} candidate points; entropy in nats)")
    return best_theta


# --------------------------------------------------------------------------- #
# 2. EntropyModel -- a small causal byte LM that emits per-byte H(x_t).         #
# --------------------------------------------------------------------------- #
class EntropyModel:
    """Loads a consolidated byte-level LMTransformer (apps/main) and computes per-byte entropies.

    Fork-safe: loaded on CPU by default with map_location, in fp32, WITHOUT the unconditional
    .cuda() of apps.main.generate.load_consolidated_model_and_tokenizer (which crashes in a forked
    dataloader worker -- review #4). Pass device='cuda' explicitly for the calibration / offline-
    precompute CLI, which runs in the main process.

    Alignment: input tokens are [BOS, b_0, ..., b_{k-1}]; the LM logit at position i predicts token
    i+1, so logit[0] -> p(b_0), logit[i] -> p(b_i | b_{<i}). H(b_i) = entropy(softmax(logit[i])).
    The entropy model is trained with EOS between documents but scored on BOS-only windows here (a
    minor tail-distribution detail, documented).
    """

    def __init__(self, ckpt_path: str, device: Optional[str] = None, dtype: str = "fp32"):
        import json, os
        from pathlib import Path
        import torch
        from apps.main.transformer import LMTransformer, LMTransformerArgs
        import dataclasses
        self._torch = torch
        # Fork-safe default CPU (the dataloader forks workers; re-init CUDA there crashes -- review #4).
        # Override with ENTROPY_DEVICE=cuda only when workers are NOT forked (e.g. num_workers=0 debug)
        # or when precomputing in the main process; the CLI passes device='cuda' explicitly.
        self.device = device or os.environ.get("ENTROPY_DEVICE") or "cpu"
        ckpt = Path(ckpt_path)
        with open(ckpt / "params.json") as f:
            cfg = json.load(f)
        # Byte->token-id convention (lets us load foreign byte-LMs e.g. Meta's facebook/blt-entropy):
        # a raw byte b is fed as id (b + byte_offset); bos_id is prepended at sequence start.
        # Defaults reproduce lingua's ByteTokenizer (no offset, BOS=256). BLT uses offset=4, bos=1.
        self.byte_offset = int(cfg.get("byte_offset", 0))
        self.bos_id = int(cfg.get("bos_id", BYTE_BOS))
        fields = {fld.name for fld in dataclasses.fields(LMTransformerArgs)}
        margs = LMTransformerArgs(**{k: v for k, v in cfg["model"].items() if k in fields})
        self.model = LMTransformer(margs)
        st = torch.load(ckpt / "consolidated.pth", map_location="cpu", weights_only=True)
        self.model.load_state_dict(st["model"])
        self.model = self.model.to(self.device).float().eval()  # fp32: no bf16 near-threshold flips
        self.sliding_window = int(getattr(margs, "sliding_window", 0) or 0)
        self.max_seqlen = int(getattr(margs, "max_seqlen", 0) or 0) or 8192
        # Extend RoPE so the GPU-batched boundary path (entropy_level_mask_gpu) can feed [BOS]+seq_len
        # (e.g. an 8192-token AU-Net batch -> 8193) without overflowing the precomputed freqs_cis.
        # reshape_for_broadcast slices freqs_cis to the actual seqlen, so a larger buffer is safe for
        # all shorter forwards; CPU chunking still caps windows at the ORIGINAL self.max_seqlen.
        try:
            from lingua.transformer import precompute_freqs_cis
            re = self.model.rope_embeddings
            ext = self.max_seqlen + 256
            if re.freqs_cis.shape[0] < ext:
                re.max_seqlen = ext
                re.freqs_cis = precompute_freqs_cis(dim=re.head_dim, end=ext, theta=re.theta).to(
                    re.freqs_cis.device, re.freqs_cis.dtype)
                self.model.max_seqlen = ext  # BaseTransformer.forward reads freqs_cis[0:model.max_seqlen]
                # Also raise the CPU-chunking cap to the extended capacity so an AU-Net-length seq
                # (e.g. 8192) is SINGLE-forwarded on CPU exactly like the GPU batched path -> the two
                # produce identical boundaries (train==eval). cap = self.max_seqlen-1 still keeps
                # [BOS]+window <= buffer. Long docs (> ext-1) still chunk safely.
                self.max_seqlen = ext
        except Exception as e:
            logger.warning(f"EntropyModel: could not extend RoPE buffer ({e}); GPU path may cap at "
                           f"max_seqlen-1 sequences.")
        # Optional low-precision inference dtype. fp16 is ~5x faster on GPU (enables tensor cores AND
        # the flash/mem-efficient SDPA kernel, which fp32 cannot use -> fp32 falls back to the O(n^2)
        # math path). fp16 flips only ~0.02% of near-threshold boundaries vs fp32; bf16 flips ~0.2%
        # (its 7-bit mantissa rounds the entropy more coarsely). Cast AFTER building RoPE in fp32 so
        # freqs_cis is derived at full precision, then downcast (matches the validated bench path).
        # CPU stays fp32: fp16/bf16 matmuls are slow/unsupported on CPU. softmax/entropy in
        # entropy_level_mask_gpu is always done in .float(), so only the transformer runs low-precision.
        _DT = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
        tdt = _DT.get(dtype, torch.float32)
        if self.device == "cpu" and tdt != torch.float32:
            logger.warning(f"EntropyModel: dtype={dtype} requested on CPU; forcing fp32 "
                           f"(fp16/bf16 unsupported/slow on CPU).")
            tdt = torch.float32
        if tdt != torch.float32:
            self.model = self.model.to(tdt)
        self.dtype = {torch.float32: "fp32", torch.float16: "fp16", torch.bfloat16: "bf16"}[tdt]
        if self.sliding_window <= 0:
            logger.warning("EntropyModel: sliding_window is unset (full-context attention); "
                           "batch/stream parity uses max_seqlen windowing instead.")
        # left context that guarantees a full receptive field for the scored byte
        self._ctx = self.sliding_window if self.sliding_window > 0 else (self.max_seqlen - 1)
        # bounded window fed per scored byte in streaming (also the batch-chunk overlap floor)
        self._win = min(self.max_seqlen - 1, max(2 * self._ctx, 256))
        logger.info(f"EntropyModel loaded from {ckpt_path} on {self.device} ({self.dtype}) "
                    f"sliding_window={self.sliding_window} max_seqlen={self.max_seqlen} "
                    f"ctx={self._ctx} stream_win={self._win}")

    def _entropy_of_window(self, window_bytes: List[int]):
        """Entropy for EVERY byte in `window_bytes`, scored from [BOS]+window. Returns torch (len,)."""
        torch = self._torch
        inp = torch.tensor([BYTE_BOS] + list(window_bytes), dtype=torch.long,
                           device=self.device).unsqueeze(0)
        logits = self.model(inp)                     # (1, len+1, V); builds sliding causal mask
        logp = torch.log_softmax(logits[0].float(), dim=-1)
        p = logp.exp()
        H = -(p * logp).sum(dim=-1)                  # (len+1,)
        return H[:len(window_bytes)].cpu()           # logit[i] -> p(window[i]); drop the trailing pred

    def _segment_entropies(self, seg: List[int]):
        """Per-byte H for one context segment (no internal newline reset). Single forward when it
        fits max_seqlen; else slide with overlap >= ctx so kept bytes never see the chunk's fresh BOS
        (RoPE relative-invariance then makes the kept region identical to a single forward)."""
        torch = self._torch
        n = len(seg)
        if n == 0:
            return torch.zeros(0)
        cap = self.max_seqlen - 1                     # max BYTES per forward (+BOS = max_seqlen)
        if n <= cap:
            return self._entropy_of_window(seg)
        out = torch.empty(n, dtype=torch.float32)
        overlap = min(self._ctx, cap // 2)            # >= sliding_window, and < cap
        stride = cap - overlap                        # NEW bytes scored per chunk
        start = 0
        while start < n:
            end = min(start + stride, n)              # new region [start, end)
            ctx = max(0, start - overlap)             # extra left context (discarded below)
            # window = seg[ctx:end], len = (end-start)+(start-ctx) <= stride+overlap = cap <= max_seqlen-1
            H = self._entropy_of_window(seg[ctx:end])
            out[start:end] = H[(start - ctx):(end - ctx)]
            start = end
        return out

    def entropies(self, byte_seq: List[int], newline_reset: bool = False) -> np.ndarray:
        """Per-byte H(x_t), length len(byte_seq). `newline_reset` restarts the LM context after each
        '\\n' (BLT sec 4.4). Streaming mirrors this exactly (see EntropyIncrementalParser)."""
        torch = self._torch
        with torch.no_grad():
            bs = list(byte_seq)
            if not newline_reset:
                return self._segment_entropies(bs).numpy()
            out = np.empty(len(bs), dtype=np.float32)
            seg_start = 0
            for i, b in enumerate(bs):
                if b == NEWLINE:                       # newline is the last byte of its segment
                    out[seg_start:i + 1] = self._segment_entropies(bs[seg_start:i + 1]).numpy()
                    seg_start = i + 1
            if seg_start < len(bs):
                out[seg_start:] = self._segment_entropies(bs[seg_start:]).numpy()
            return out

    def entropy_next(self, context_bytes: List[int]) -> float:
        """H(x_t) for the byte that would follow `context_bytes` (already newline-segmented & bounded
        by the caller). Used by the streaming parser; matches the batch path's scored value."""
        torch = self._torch
        with torch.no_grad():
            inp = torch.tensor([BYTE_BOS] + list(context_bytes), dtype=torch.long,
                               device=self.device).unsqueeze(0)
            logits = self.model(inp)
            logp = torch.log_softmax(logits[0, -1].float(), dim=-1)
            return float(-(logp.exp() * logp).sum().item())


# --------------------------------------------------------------------------- #
# 2b. Batched GPU path (Option A: on-the-fly boundaries in the AU-Net train step)#
# --------------------------------------------------------------------------- #
def entropy_level_mask_gpu(em: "EntropyModel", input_ids, rule: str, theta: float):
    """Per-byte patch-START level_mask for a BATCH, computed on the entropy model's device. Used by
    apps/aunet/train.py to OVERRIDE the dataloader placeholder when regex.entropy_gpu is set, so the
    expensive entropy forward runs batched on GPU in the main process (not per-seq in CPU workers).

    input_ids: LongTensor (bsz, seq) -- the AU-Net byte batch. To MATCH the CPU path exactly (which
    prepends BYTE_BOS in EntropyModel.entropies), we likewise prepend BOS and score the original
    positions, so H_b[:, t] == EntropyModel.entropies(seq)[t] and starts == entropy_patch_starts:
        x        = [BOS, input_ids]              (bsz, seq+1)
        logits   = lm(x); logits[:, i] -> x[:, i+1]
        H_b[:,t] = entropy(logits[:, t])         = surprise about input_ids[:, t]   (t in [0, seq))
        global   : boundary at t  iff  H_b[:, t]              > theta     (t >= 1)
        monotonic: boundary at t  iff  H_b[:, t]-H_b[:, t-1]  > theta     (t >= 1)
    Column 0 is left 0 (model forces the first patch start via get_pool_mask(force_first=True)).
    Returns LongTensor (bsz, seq) in {0,1}. Requires the entropy model's max_seqlen >= seq+1."""
    torch = em._torch
    dev = next(em.model.parameters()).device
    x = input_ids.to(dev) + em.byte_offset                 # raw bytes -> this model's byte token ids
    bsz = x.shape[0]
    bos = torch.full((bsz, 1), em.bos_id, dtype=torch.long, device=dev)
    x = torch.cat([bos, x], dim=1)                          # (bsz, seq+1)
    with torch.no_grad():
        logits = em.model(x)                                # (bsz, seq+1, V)
        logp = torch.log_softmax(logits.float(), dim=-1)
        H = -(logp.exp() * logp).sum(dim=-1)                # (bsz, seq+1) nats
    Hb = H[:, : input_ids.shape[1]]                         # Hb[:,t] = surprise about input_ids[:,t]
    if rule == "global":
        hit = Hb > theta
    elif rule == "monotonic":
        dH = torch.zeros_like(Hb)
        dH[:, 1:] = Hb[:, 1:] - Hb[:, :-1]
        hit = dH > theta
    else:
        raise ValueError(f"unknown entropy rule={rule!r}")
    hit[:, 0] = False                                       # forced model-side (force_first)
    return hit.to(torch.long)


def _gpu_cpu_parity(em: "EntropyModel", byte_seq: List[int], rule: str, theta: float) -> dict:
    """Validate train(GPU-batched) == eval/data(CPU) alignment: the GPU level_mask starts must equal
    EntropyPatcher.boundary_positions on the same byte_seq. Alignment is model-independent, so a
    random-init model suffices to test it before the real entropy model exists."""
    import torch
    gpu_mask = entropy_level_mask_gpu(em, torch.tensor([byte_seq], dtype=torch.long), rule, theta)[0]
    gpu_starts = [i for i, v in enumerate(gpu_mask.tolist()) if v]
    cpu_starts = entropy_patch_starts(em.entropies(byte_seq), rule, theta)
    return {"gpu_starts": gpu_starts, "cpu_starts": cpu_starts, "match": gpu_starts == cpu_starts}


# --------------------------------------------------------------------------- #
# 3. EntropyPatcher -- entropies + rule -> patch starts (the data-pipeline API).#
# --------------------------------------------------------------------------- #
class EntropyPatcher:
    """Holds an EntropyModel + (rule, theta) and emits patch-start positions for a byte list.

    Drop-in for the trie in the entropy branch of RegexPool: boundary_positions() returns the same
    kind of patch-START indices the trie's online_byte_boundaries returns under root placement.
    """

    def __init__(self, model_path: str, rule: str = "monotonic", theta: float = 0.0,
                 newline_reset: bool = False, device: Optional[str] = None):
        assert rule in ("global", "monotonic"), rule
        self.model_path = model_path
        self.rule = rule
        self.theta = float(theta)
        self.newline_reset = bool(newline_reset)
        self._device = device
        self._model: Optional[EntropyModel] = None
        self._bps_logged = False

    @property
    def model(self) -> EntropyModel:
        if self._model is None:
            self._model = EntropyModel(self.model_path, device=self._device)
        return self._model

    def entropies(self, byte_seq: List[int]) -> np.ndarray:
        return self.model.entropies(byte_seq, newline_reset=self.newline_reset)

    def boundary_positions(self, byte_seq: List[int]) -> List[int]:
        """Internal patch-start byte indices (t >= 1). Index 0 forced by online_levels_mask."""
        if len(byte_seq) <= 1:
            return []
        H = self.entropies(byte_seq)
        starts = entropy_patch_starts(H, self.rule, self.theta)
        if not self._bps_logged:                       # first-call sanity (review #8: catch theta=0.0)
            self._bps_logged = True
            bps = bytes_per_patch(len(byte_seq), len(starts))
            msg = (f"entropy patcher: rule={self.rule} theta={self.theta:.4f} newline_reset="
                   f"{self.newline_reset} -> first-seq {bps:.2f} bytes/patch")
            if bps < 2.0 or bps > 12.0:
                logger.warning(msg + "  <-- OUT OF PLAUSIBLE BAND; is theta calibrated? "
                               "(theta=0.0 placeholder gives a degenerate, non-iso-FLOP run)")
            else:
                logger.info(msg)
        return starts


# --------------------------------------------------------------------------- #
# 4. Streaming parser for generation (matches ByteTrieIncrementalParser).       #
# --------------------------------------------------------------------------- #
class EntropyIncrementalParser:
    """Streaming entropy patcher for generation. Same interface as ByteTrieIncrementalParser
    (feed / committed_levels / snapshot / restore / pos_at_root / finalize) used by
    generate_bt.py:online_bt_loop. Placement is ROOT (patch start).

    Entropy boundaries are FULLY causal (the decision at byte t uses H(x_t) = f(x_{<t}), known before
    x_t is emitted) and never revised, so commit_margin = 0: every fed byte is committed immediately
    and the bt loop's rollback machinery never fires. Mirrors the batch path EXACTLY: newline context
    reset (when patcher.newline_reset) and a bounded [BOS]+window forward so H(x_t) equals
    EntropyModel.entropies(...)[t] (review #2/#3). Cost is one bounded forward per byte; a small-window
    model can be KV-cached / table-ized (BLT sec 4.2) -- left as a follow-up.
    """

    def __init__(self, patcher: EntropyPatcher):
        self.patcher = patcher
        self.buf: List[int] = []          # full emitted byte stream
        self.levels: List[int] = []
        self._seg_start = 0               # index in buf where the current newline-segment began
        self._prev_H: Optional[float] = None  # H(x_{t-1}) within the current segment (monotonic rule)
        self.placement = "root"

    def _context_window(self) -> List[int]:
        """Bounded left context for the byte about to be appended: the current newline-segment,
        capped to the model's stream window so it (a) never overflows max_seqlen and (b) always
        contains >= sliding_window real bytes -> matches the batch forward by RoPE relative-invariance."""
        seg = self.buf[self._seg_start:]
        win = self.patcher.model._win
        return seg[-win:] if len(seg) > win else seg

    def feed(self, byte: int) -> int:
        b = int(byte)
        H = self.patcher.model.entropy_next(self._context_window())
        t = len(self.buf)
        if t == 0:
            boundary = 1   # first byte always starts the first patch (matches forced level_mask[0]=1)
        elif self.patcher.rule == "global":
            boundary = 1 if H > self.patcher.theta else 0
        else:  # monotonic; _prev_H is None right after a newline reset -> no boundary across the reset
            boundary = 1 if (self._prev_H is not None and (H - self._prev_H) > self.patcher.theta) else 0
        self.buf.append(b)
        self.levels.append(boundary)
        if self.patcher.newline_reset and b == NEWLINE:
            self._seg_start = len(self.buf)  # next byte starts a fresh LM context (BLT 4.4)
            self._prev_H = None
        else:
            self._prev_H = H
        return len(self.buf)

    @property
    def pos_at_root(self) -> int:
        return len(self.buf)  # margin 0: everything committed

    def committed_levels(self) -> List[int]:
        # margin-0: the whole list is committed (cf. the trie parser's levels[:_committed]); intentional.
        return list(self.levels)

    def finalize(self) -> List[int]:
        return list(self.levels)

    def snapshot(self):
        return (list(self.buf), list(self.levels), self._seg_start, self._prev_H)

    def restore(self, snap) -> None:
        buf, levels, seg_start, prev_H = snap
        self.buf = list(buf)
        self.levels = list(levels)
        self._seg_start = seg_start
        self._prev_H = prev_H


# --------------------------------------------------------------------------- #
# 5. CLI: calibrate theta on DOCUMENT-shaped inputs (review #5).                #
# --------------------------------------------------------------------------- #
def _read_documents(path: str, jsonl_field: Optional[str], doc_sep: str, max_docs: int) -> List[str]:
    docs: List[str] = []
    if jsonl_field:
        import json
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    docs.append(str(json.loads(line)[jsonl_field]))
                except Exception:
                    continue
                if len(docs) >= max_docs:
                    break
    else:
        raw = open(path, encoding="utf-8", errors="replace").read()
        docs = [d for d in raw.split(doc_sep) if d][:max_docs]
    return docs


def _main():
    """python -m apps.aunet.data.entropy_patch --ckpt <consolidated_dir> --text-file <f> \
            --rule monotonic --target-bps 4.5 [--jsonl-field text] [--newline-reset]

    Calibrates theta on DOCUMENT-shaped inputs through the SAME entropies(..., newline_reset=...)
    path the dataloader uses (NOT per-line, which over-counts BOS-primed line starts -- review #5).
    Verify the achieved bytes/patch on held-out DCLM AND an MCQ-shaped probe before any FLOP claim."""
    import argparse
    logging.basicConfig(level=logging.INFO)
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="consolidated entropy-model dir (params.json + consolidated.pth)")
    ap.add_argument("--text-file", required=True, help="utf-8 corpus")
    ap.add_argument("--jsonl-field", default=None, help="if set, parse each line as JSON; use this field as a document")
    ap.add_argument("--doc-sep", default="\n\n", help="document separator for plain-text input (default: blank line)")
    ap.add_argument("--rule", default="monotonic", choices=["global", "monotonic"])
    ap.add_argument("--target-bps", type=float, default=4.5)
    ap.add_argument("--newline-reset", action="store_true", help="MUST match the training config's entropy_newline_reset")
    ap.add_argument("--max-docs", type=int, default=2000)
    ap.add_argument("--device", default=None, help="cuda / cpu (default: cuda if available)")
    args = ap.parse_args()

    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = EntropyModel(args.ckpt, device=device)
    docs = _read_documents(args.text_file, args.jsonl_field, args.doc_sep, args.max_docs)
    assert docs, "no documents read"
    ent = [model.entropies(list(d.encode()), newline_reset=args.newline_reset) for d in docs]
    theta = calibrate_theta(ent, args.rule, args.target_bps)
    print(f"# paste into the config's data.regex block:\nentropy_rule: {args.rule}\n"
          f"entropy_theta: {theta:.4f}\nentropy_newline_reset: {bool(args.newline_reset)}")


if __name__ == "__main__":
    _main()
