"""Batched decode throughput + correctness for H-Net 1-stage XL (released modules and weights unchanged).

The released decoder is batch-1 only (HNetForCausalLM.step asserts B == 1; ChunkLayer.step feeds the selected
rows to the main network, which then indexes the first B' KV-cache rows). This is the batched counterpart of the
paper's batch-1 CUDA-graph decoder (inference_speed/hnet/hnet_fast.py),
built the same way as the byte models' paper-setting batched decoder (bench_batched.py, bucket=paper):

  graph A  = embed -> encoder.step (Mamba2 x4) -> residual_proj -> routing.step            (all B rows)
  host reads the B boundary bits (sync 1)
  graph B1 = main.step (Transformer x24) on ALL B rows -> dechunk (EMA) -> residual -> decoder.step -> head -> argmax
             (any row closes a chunk; only those rows advance their main-network length / take the main output)
  graph B0 = dechunk (EMA carry) -> residual -> decoder.step -> head -> argmax               (no row closes a chunk)
  host reads the B argmax bytes (sync 2)

Per-row state: the main-network KV cache position (lengths_per_sample, flash_attn_with_kvcache cache_seqlens);
rows that do not close a chunk write their key/value at their own next slot, which is overwritten by their next
chunk and never attended to as history. The main-network KV cache holds chunks only (capacity = max prompt
chunks + steps + 8), not bytes. Prompts are prefilled one row at a time with the released forward (the released
prefill is batch-1 too) and copied into row r of the batched state.

Protocol = bench_batched.py: BOS(254) + `prompt_bytes` DCLM bytes from slices 1..B*n_batches (`stride` apart),
teacher-forced on each slice's continuation for steps-1 lock-step steps, warm-up = the first timed batch, then
n_batches timed batches; wall per step includes both host syncs.

  python hnet_batched.py B=8 prompt_bytes=3839 stride=8192 steps=256 n_batches=3 [check=1] [timing=0] [OUT=...]
check=1: per-row logits / argmax / boundary of the batched decoder vs the batch-1 graph decoder (which matches
the released step(): max|d| 0, argmax 100%, boundary 100%), and invariance to reversing the row order.
"""
import dataclasses, glob, json, os, statistics, sys, time

import torch

A = dict(a.split("=", 1) for a in sys.argv[1:])
REPO = os.environ.get("HNET_REPO", "/path/to/workspace/hnet")
sys.path.insert(0, REPO)
from hnet.models.config_hnet import AttnConfig, HNetConfig, SSMConfig
from hnet.models.mixer_seq import HNetForCausalLM

TEXT = os.environ.get("REAL_TEXT", "/path/to/workspace/AUNet/reports/bpb_windows.jsonl")
HUB = os.environ.get("HF_HUB_DIR", "/path/to/home/.cache/huggingface/hub")
NAME = A.get("model", "hnet_1stage_XL")
B = int(A.get("B", 1))
PB, STEPS, NB, STRIDE = int(A.get("prompt_bytes", 3839)), int(A.get("steps", 256)), int(A.get("n_batches", 3)), int(A.get("stride", 8192))
CHECK, TIMING = A.get("check", "0") == "1", A.get("timing", "1") == "1"
BOS = 254
big = ("\n".join(json.loads(l)["text"] for l in open(TEXT))).encode()
n_slices = len(big) // STRIDE - 2
NB = max(1, min(NB, n_slices // B))
assert NB * B <= n_slices, f"not enough text slices for B={B}"
units = [([BOS] + list(big[i * STRIDE:i * STRIDE + PB]), list(big[i * STRIDE + PB:i * STRIDE + PB + STEPS]))
         for i in range(1, NB * B + 1)]
batches = [units[i * B:(i + 1) * B] for i in range(NB)]

cfg = json.load(open(f"{REPO}/configs/{NAME}.json"))
assert len(cfg["arch_layout"]) == 3 and len(cfg["arch_layout"][1]) == 1, "written for 1-stage H-Net"
cfg["ssm_cfg"], cfg["attn_cfg"] = SSMConfig(**cfg["ssm_cfg"]), AttnConfig(**cfg["attn_cfg"])
model = HNetForCausalLM(HNetConfig(**cfg), device="cuda", dtype=torch.bfloat16)
wp = glob.glob(f"{HUB}/models--cartesia-ai--{NAME}/snapshots/*/{NAME}.pt")[0]
model.load_state_dict(torch.load(wp, map_location="cuda", weights_only=False))
model.eval()
bb = model.backbone
# attn=sdpa: the main network's decode attention through PyTorch SDPA instead of the released
# flash_attn_with_kvcache (rotary at each row's own position, K/V written at that row's slot, then SDPA with a
# boolean mask kv_idx <= position, i.e. the memory-efficient kernel as in the byte models' paper-setting trunk).
# Same math; prefill, encoder/decoder (Mamba-2) and weights unchanged.
ATTN = A.get("attn", "flash")
import torch.nn.functional as F
from hnet.modules import mha as _mha
from hnet.modules.rotary import apply_rotary_emb_torch
_FLASH_STEP = _mha.CausalMHA._apply_rotary_update_kvcache_attention


def _sdpa_step(self, q, kv, inference_params):
    """q: (B, 1, H, D), kv: (B, 1, 2, H, D); same contract as CausalMHA._apply_rotary_update_kvcache_attention."""
    assert self.window_size == -1, "SDPA decode path written for global attention (main network)"
    Bq = q.shape[0]
    if inference_params.lengths_per_sample is not None:
        pos = inference_params.lengths_per_sample[:Bq].long()
    else:
        pos = torch.full((Bq,), inference_params.seqlen_offset, dtype=torch.long, device=q.device)
    k, v = kv[:, :, 0], kv[:, :, 1]
    if self.rotary_emb_dim > 0:
        self.rotary_emb._update_cos_sin_cache(inference_params.max_seqlen, device=q.device, dtype=q.dtype)
        cos = self.rotary_emb._cos_cached.index_select(0, pos)[:, None]       # (B, 1, rot/2)
        sin = self.rotary_emb._sin_cached.index_select(0, pos)[:, None]
        q = apply_rotary_emb_torch(q, cos, sin, self.rotary_emb.interleaved)
        k = apply_rotary_emb_torch(k, cos, sin, self.rotary_emb.interleaved)
    cache = inference_params.key_value_memory_dict[self.layer_idx][:Bq]       # (B, L, 2, H, D)
    rows = torch.arange(Bq, device=q.device)
    cache[:, :, 0].index_put_((rows, pos), k[:, 0])
    cache[:, :, 1].index_put_((rows, pos), v[:, 0])
    L = cache.shape[1]
    mask = (torch.arange(L, device=q.device)[None, :] <= pos[:, None])[:, None, None, :]
    o = F.scaled_dot_product_attention(q.transpose(1, 2), cache[:, :, 0].transpose(1, 2), cache[:, :, 1].transpose(1, 2),
                                       attn_mask=mask, scale=self.softmax_scale)
    return o.transpose(1, 2)


def use_attn(kind):
    _mha.CausalMHA._apply_rotary_update_kvcache_attention = _sdpa_step if kind == "sdpa" else _FLASH_STEP


use_attn(ATTN)

res = {"gpu": torch.cuda.get_device_name(), "model": NAME, "host": os.uname().nodename, "B": B, "attn": ATTN,
       "prompt_bytes": PB, "steps": STEPS, "n_batches": NB, "stride": STRIDE}


def tensors_of(o, acc):
    if isinstance(o, torch.Tensor):
        acc.append(o)
    elif dataclasses.is_dataclass(o):
        for f in dataclasses.fields(o):
            tensors_of(getattr(o, f.name), acc)
    elif isinstance(o, dict):
        for v in o.values():
            tensors_of(v, acc)
    elif isinstance(o, (list, tuple)):
        for v in o:
            tensors_of(v, acc)
    return acc


@torch.inference_mode()
def prefill_one(prompt, cap):
    c = model.allocate_inference_cache(1, cap, dtype=torch.bfloat16)
    p = torch.tensor([prompt], device="cuda")
    model(p, mask=torch.ones_like(p, dtype=torch.bool), inference_params=c)
    return c


@torch.inference_mode()
def chunk_count(prompt):
    c = prefill_one(prompt, len(prompt) + 8)
    n = c.main_network_state.main_network_state.seqlen_offset
    del c
    return n


class BatchedHNet:
    """Lock-step decoder for len(prompts) rows; three CUDA graphs per step (see module docstring)."""

    def __init__(self, prompts, steps):
        R = len(prompts)
        n = [chunk_count(p) for p in prompts]
        cap = max(n) + steps + 8                                  # main-network slots (chunks), not bytes
        self.c = model.allocate_inference_cache(R, cap, dtype=torch.bfloat16)
        dst = tensors_of(self.c, [])
        for r, p in enumerate(prompts):
            src = tensors_of(prefill_one(p, cap), [])
            assert len(src) == len(dst)
            for d, s in zip(dst, src):
                assert d.shape[0] == R and s.shape[0] == 1 and d.shape[1:] == s.shape[1:], (d.shape, s.shape)
                d[r].copy_(s[0])
            torch.cuda.empty_cache()
        self.mp = self.c.main_network_state.main_network_state
        for kv in self.mp.key_value_memory_dict.values():        # zero the unused main-network slots: the released
            for r in range(R):                                    # cache is torch.empty; flash reads only up to
                kv[r, n[r]:].zero_()                              # cache_seqlens, a masked SDPA multiplies them by 0
        self.mp.seqlen_offset = max(n)                            # only checked > 0 by the released attention
        self.mp.lengths_per_sample = torch.tensor(n, dtype=torch.int32, device="cuda")
        self.last = self.c.dechunk_state.last_value
        self.tok = torch.zeros(R, 1, dtype=torch.long, device="cuda")
        self.ones = torch.ones(R, 1, 1, device="cuda", dtype=torch.float32)
        self.R, self.cap, self.n_prompt_chunks = R, cap, n
        snap = [(t, t.clone()) for t in tensors_of(self.c, [])]
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.inference_mode():       # warm-up (Triton autotune) outside capture
            for _ in range(2):
                o = self._a(); self._b(True, *o); self._b(False, *o)
        torch.cuda.current_stream().wait_stream(s)
        pool = torch.cuda.graph_pool_handle()
        with torch.inference_mode():
            self.ga = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.ga, pool=pool):
                self.a_out = self._a()
            self.gb, self.b_out = {}, {}
            for b in (True, False):
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=pool):
                    self.b_out[b] = self._b(b, *self.a_out)
                self.gb[b] = g
        for t, v in snap:                                         # undo what warm-up / capture wrote
            t.copy_(v)
        torch.cuda.synchronize()

    def _a(self):
        h = model.embeddings(self.tok)
        h = bb.encoder.step(h, self.c.encoder_state)
        rs = bb.residual_proj(h.to(dtype=bb.residual_proj.weight.dtype))
        bp = bb.routing_module.step(h, self.c.routing_module_state)
        return h, rs, bp.boundary_prob, bp.boundary_mask

    def _b(self, any_boundary, h, rs, bprob, bmask):
        if any_boundary:                                          # main network on every row, used where bmask
            hi, _ = bb.main_network.step(h, self.c.main_network_state)
            self.mp.lengths_per_sample.add_(bmask.to(torch.int32))
            p = torch.where(bmask, bprob[:, -1].clamp(min=1e-4, max=1 - 1e-4), torch.zeros_like(bprob[:, -1]))
            p = p.to(hi.dtype).unsqueeze(-1)
            result = p * hi.squeeze(1) + (1 - p) * self.last      # DeChunkLayer.step, row-wise
        else:                                                     # p = 0 on every row -> result = last
            p = torch.zeros(self.R, 1, device="cuda", dtype=self.last.dtype)
            result = p * torch.zeros_like(self.last) + (1 - p) * self.last
        self.last.copy_(result)
        hs = result.unsqueeze(1)
        hs = bb.residual_func(hs.to(dtype=rs.dtype), rs, self.ones).to(hs.dtype)   # out * STE(p) + residual = out + residual
        hs = bb.decoder.step(hs, self.c.decoder_state)
        logits = model.lm_head(hs)
        return logits, logits[:, -1].argmax(-1)

    def step(self, toks_dev):
        self.tok.copy_(toks_dev)
        self.ga.replay()
        bm = self.a_out[3].tolist()                               # sync 1: boundary bits
        k = sum(bm)
        self.gb[k > 0].replay()
        am = self.b_out[k > 0][1].tolist()                        # sync 2: sampled bytes
        return am, bm, k


@torch.inference_mode()
def run_batch(batch, collect=False):
    dec = BatchedHNet([p for p, _ in batch], STEPS)
    cont = torch.tensor([c for _, c in batch], device="cuda")    # R x STEPS
    walls, ks, lgs, bnds = [], [], [], []
    for i in range(STEPS - 1):
        torch.cuda.synchronize()
        t = time.perf_counter()
        am, bm, k = dec.step(cont[:, i:i + 1])
        walls.append((time.perf_counter() - t) * 1e3)
        ks.append(k)
        if collect:
            lgs.append(dec.b_out[k > 0][0][:, -1].float().clone()); bnds.append(bm)
    del dec
    torch.cuda.empty_cache()
    return dict(walls=walls, k=ks, logits=lgs, bnd=bnds)


# ---------------- correctness: batched vs batch-1 graph decoder ----------------
if CHECK:
    batch = batches[0]
    ob = run_batch(batch, collect=True)
    rows = []
    for r, (p, c) in enumerate(batch):
        o1 = run_batch([(p, c)], collect=True)                   # the same decoder at R=1 = paper bs1 graph path
        L1 = torch.stack(o1["logits"])[:, 0]; Lb = torch.stack(ob["logits"])[:, r]
        rows.append({"max_abs": float((L1 - Lb).abs().max()),
                     "argmax_agree": float((L1.argmax(-1) == Lb.argmax(-1)).float().mean()),
                     "boundary_equal": [x[0] for x in o1["bnd"]] == [x[r] for x in ob["bnd"]]})
    # R=1 batched decoder vs the released step() (batch 1, full-length cache), first row
    p0, c0 = batch[0]
    o1 = run_batch([(p0, c0)], collect=True)
    use_attn("flash")                                                     # reference = released step() as released
    rc = prefill_one(p0, len(p0) + STEPS + 8)
    ref, rb = [], []
    toks = torch.tensor(c0, device="cuda")
    with torch.inference_mode():
        for i in range(STEPS - 1):
            o = model.step(toks[i].view(1, 1), rc)
            ref.append(o.logits[0, -1].float().clone()); rb.append(bool(o.bpred_output[0].boundary_mask.item()))
    del rc
    use_attn(ATTN)
    L1 = torch.stack(o1["logits"])[:, 0]; Lr = torch.stack(ref)
    rel = {"max_abs": float((L1 - Lr).abs().max()), "argmax_agree": float((L1.argmax(-1) == Lr.argmax(-1)).float().mean()),
           "boundary_equal": [x[0] for x in o1["bnd"]] == rb}
    print(f"[check] R=1 batched vs released step(): {rel}", flush=True)
    orv = run_batch(batch[::-1], collect=True)
    perm_equal = all(torch.equal(a, b.flip(0)) for a, b in zip(ob["logits"], orv["logits"]))
    vs_flash = None
    if ATTN == "sdpa":                                                    # same batch through the released flash kernel
        use_attn("flash"); of = run_batch(batch, collect=True); use_attn(ATTN)
        Lf = torch.stack(of["logits"]); Ls = torch.stack(ob["logits"])
        vs_flash = {"max_abs": float((Lf - Ls).abs().max()), "argmax_agree": float((Lf.argmax(-1) == Ls.argmax(-1)).float().mean()),
                    "boundary_rows_equal": sum(int([x[r] for x in of["bnd"]] == [x[r] for x in ob["bnd"]]) for r in range(len(batch)))}
        print(f"[check] batched sdpa vs batched flash (same batch): {vs_flash}", flush=True)
    res["check"] = {"rows": rows, "reverse_order_bitwise_equal": perm_equal, "r1_vs_released_step": rel, "sdpa_vs_flash": vs_flash}
    print(f"[check] batched vs R=1: argmax min {min(x['argmax_agree'] for x in rows):.4f} mean "
          f"{statistics.mean(x['argmax_agree'] for x in rows):.4f}, max|d| {max(x['max_abs'] for x in rows):.3f}, "
          f"boundaries equal {sum(x['boundary_equal'] for x in rows)}/{len(rows)}, reversed rows bitwise equal {perm_equal}",
          flush=True)

# ---------------- timing ----------------
if TIMING:
    torch.cuda.reset_peak_memory_stats()
    run_batch(batches[0])                                         # warm-up
    W, K_ = [], []
    for bt in batches:
        o = run_batch(bt)
        W += o["walls"]; K_ += o["k"]
    emitted = len(W) * B                                          # one byte per stream per step
    tot = sum(W) / 1e3
    srt = sorted(W)
    d = {"ms_per_step": statistics.mean(W), "median_ms": statistics.median(W),
         "p99_ms": srt[min(len(srt) - 1, int(0.99 * len(srt)))],
         "agg_bytes_per_s": emitted / tot, "bytes_per_step_per_stream": 1.0,
         "ms_per_byte_per_stream": statistics.mean(W), "peak_mem_gib": torch.cuda.max_memory_allocated() / 2 ** 30,
         "trunk_call_rate": sum(1 for x in K_ if x) / len(K_), "mean_k": statistics.mean(K_),
         "mean_K_when_called": B, "boundary_rate": statistics.mean(K_) / B,
         "ms_trunk_step": statistics.mean([w for w, x in zip(W, K_) if x] or [0]),
         "ms_local_step": statistics.mean([w for w, x in zip(W, K_) if not x] or [0]), "walls": W, "k": K_}
    res["timing"] = d
    print(f"hnet B={B}: {d['ms_per_step']:.2f} ms/step (median {d['median_ms']:.2f}, p99 {d['p99_ms']:.2f}) "
          f"{d['agg_bytes_per_s']:.0f} B/s aggregate, {d['ms_per_byte_per_stream']:.2f} ms/byte per stream, "
          f"peak {d['peak_mem_gib']:.1f} GiB | main calls {d['trunk_call_rate']:.3f} of steps, "
          f"boundary rate {d['boundary_rate']:.3f}, main step {d['ms_trunk_step']:.2f} / local step {d['ms_local_step']:.3f} ms",
          flush=True)

out = A.get("OUT") or os.environ.get("OUT")
if out:
    json.dump(res, open(out, "w"), indent=1)
