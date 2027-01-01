"""Batched decode throughput + correctness for BLT-1B (official facebookresearch/blt modules and weights).

The released code has no cached decoder (generate_nocache reruns everything per byte). The paper's batch-1
numbers use our KV-cache decoder (inference_speed/blt/blt_graph.CompiledGraphBLT:
torch.compile + CUDA graphs). This is its lock-step batched counterpart, built like the byte models'
paper-setting batched decoder (bench_batched.py, bucket=paper):

  graph A  = entropy step (-> per-row patch flag) + hash n-gram embeddings + local encoder step
             (append to each row's open patch)                                                (all B rows)
  host reads the B flags (sync 1)
  graph B1 = pool + cross-attend each row's open patch -> global step on ALL rows -> decoder slots ->
             local decoder -> logits, argmax   (some row closes a patch; only those rows advance their global
             patch count, take the new decoder slots and clear their open patch)
  graph B0 = local decoder -> logits, argmax (no row closes a patch)
  host reads the B argmax bytes (sync 2)

Local models (entropy 14 / encoder 1 / decoder 9 blocks, 512-byte windows): ring caches [R, 512, H, D]; all rows
share one position (equal-length prompts). Global (25 blocks): cache [R, G, H, D] with a per-row patch count ng[r],
per-row RoPE position ng[r] and validity mask slot <= ng[r]; rows without a new patch write their key/value at their
own next slot, which is overwritten by their next patch and never attended to as history. G = max prompt patches
+ steps + 8. Prompts are prefilled one row at a time with the official forward (blt_cached.CachedBLT.prefill) and
copied into row r.

Protocol = bench_batched.py: BOS + `prompt_bytes` DCLM bytes from slices 1..B*n_batches (`stride` apart),
teacher-forced steps-1 lock-step steps, warm-up = first timed batch, n_batches timed batches.
  python blt_batched.py B=8 threshold=1.335442066192627 prompt_bytes=3839 stride=8192 steps=256 [check=1] [OUT=...]
check=1: per-row logits / argmax / patch flags vs the batch-1 GraphBLT (same math, checked against the released
cacheless path by inference_speed/blt/check_cached.py), and invariance to reversing the row order.
"""
import json, os, socket, statistics, sys, time

import torch
import torch.nn.functional as F

A = dict(a.split("=", 1) for a in sys.argv[1:])
KV = os.environ.get("BLT_KV_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "inference_speed", "blt"))
sys.path.insert(0, KV)
WD = os.environ.get("BLT_WEIGHTS", "/path/to/workspace/AUNet/runs/ext_ci/blt_weights")
TEXT = os.environ.get("REAL_TEXT", "/path/to/workspace/AUNet/reports/bpb_windows.jsonl")
TH = float(A.get("threshold", 1.335442066192627))
B = int(A.get("B", 1))
PB, STEPS, NB, STRIDE = int(A.get("prompt_bytes", 3839)), int(A.get("steps", 256)), int(A.get("n_batches", 3)), int(A.get("stride", 8192))
CHECK, TIMING, COMPILE = A.get("check", "0") == "1", A.get("timing", "1") == "1", A.get("compile", "1") == "1"

from bytelatent.model.blt import ByteLatentTransformer, primes
from bytelatent.transformer import LMTransformer
from bytelatent.data.patcher import PatcherArgs, entropy as entropy_fn
from bytelatent.distributed import DistributedArgs
from blt_graph import GraphBLT, _cross as _cross_ref

da = DistributedArgs(); da.configure_world()
if not torch.distributed.is_initialized():
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0)); port = sk.getsockname()[1]
    torch.distributed.init_process_group(backend="nccl", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
    torch.cuda.set_device(0)
model = ByteLatentTransformer.from_pretrained(f"{WD}/blt_1b", local_files_only=True).to("cuda", torch.bfloat16).eval()
ent = LMTransformer.from_pretrained(f"{WD}/entropy", local_files_only=True).to("cuda", torch.bfloat16).eval()
patcher = PatcherArgs(threshold=TH, realtime_patching=False, patching_device="cuda").build()
patcher.entropy_model = ent

big = ("\n".join(json.loads(l)["text"] for l in open(TEXT))).encode()
n_slices = len(big) // STRIDE - 2
NB = max(1, min(NB, n_slices // B))
assert NB * B <= n_slices, f"not enough text slices for B={B}"
units = []
for i in range(1, NB * B + 1):
    seq = [1] + [b + 4 for b in big[i * STRIDE:i * STRIDE + PB + STEPS]]
    units.append((seq[:PB + 1], seq[PB + 1:PB + 1 + STEPS]))
batches = [units[i * B:(i + 1) * B] for i in range(NB)]
res = {"gpu": torch.cuda.get_device_name(), "host": os.uname().nodename, "B": B, "threshold": TH,
       "prompt_bytes": PB, "steps": STEPS, "n_batches": NB, "stride": STRIDE, "compile": COMPILE}


def _rot(q, k, f):
    """bytelatent apply_rotary_emb (seq_dim=1, one new position) with a per-row frequency f: [R or 1, D/2, 2, 2]."""
    q_ = q.reshape(*q.shape[:-1], -1, 1, 2); k_ = k.reshape(*k.shape[:-1], -1, 1, 2)
    f = f.view(f.shape[0], 1, 1, *f.shape[1:]).float()
    return (q_ * f).sum(5).flatten(3).type_as(q), (k_ * f).sum(5).flatten(3).type_as(k)


def _qkv(att, xn):
    R = xn.shape[0]
    q = att.wq(xn).view(R, 1, att.n_heads, att.head_dim)
    k = att.wk(xn).view(R, 1, att.n_kv_heads, att.head_dim)
    v = att.wv(xn).view(R, 1, att.n_kv_heads, att.head_dim)
    return q, k, v


def _block_local(blk, x, f, kc, vc, slot):
    """TransformerBlock step on a ring cache kc/vc [R, W, H, D]; every row writes slot `slot` (shared position)."""
    att = blk.attention
    q, k, v = _qkv(att, blk.attention_norm(x))
    q, k = _rot(q, k, f)
    kc.index_copy_(1, slot, k); vc.index_copy_(1, slot, v)
    o = F.scaled_dot_product_attention(q.transpose(1, 2), kc.transpose(1, 2), vc.transpose(1, 2))
    h = x + att.wo(o.transpose(1, 2).reshape(x.shape[0], 1, -1))
    return h + blk.feed_forward(blk.ffn_norm(h))


def _block_global(blk, x, f, kc, vc, rows, ng, gmask):
    """TransformerBlock step on the global cache kc/vc [R, G, H, D]; row r writes slot ng[r], sees slots <= ng[r]."""
    att = blk.attention
    q, k, v = _qkv(att, blk.attention_norm(x))
    q, k = _rot(q, k, f)
    kc.index_put_((rows, ng), k[:, 0]); vc.index_put_((rows, ng), v[:, 0])
    o = F.scaled_dot_product_attention(q.transpose(1, 2), kc.transpose(1, 2), vc.transpose(1, 2), attn_mask=gmask)
    h = x + att.wo(o.transpose(1, 2).reshape(x.shape[0], 1, -1))
    return h + blk.feed_forward(blk.ffn_norm(h))


GATTN = A.get("gattn", "sdpa")
res["gattn"] = GATTN
if GATTN == "flash":                                  # global Transformer attention via flash_attn_with_kvcache
    from flash_attn import flash_attn_with_kvcache as _fa_kv

    @torch.compiler.disable                           # C++ extension: graph break; the step is still one CUDA graph
    def _fa_call(q, kc, vc, seqlens):
        return _fa_kv(q, kc, vc, cache_seqlens=seqlens, causal=True)


def _block_global_flash(blk, x, f, kc, vc, rows, ng, seqlens):
    """As _block_global, attention by flash_attn_with_kvcache: row r attends to slots 0..ng[r] (cache_seqlens)."""
    att = blk.attention
    q, k, v = _qkv(att, blk.attention_norm(x))
    q, k = _rot(q, k, f)
    kc.index_put_((rows, ng), k[:, 0]); vc.index_put_((rows, ng), v[:, 0])
    o = _fa_call(q, kc, vc, seqlens)                  # q [R, 1, H, D], kc / vc [R, G, H, D]
    h = x + att.wo(o.reshape(x.shape[0], 1, -1))
    return h + blk.feed_forward(blk.ffn_norm(h))


_cross = _cross_ref                                   # bytelatent CrossAttention via SDPA (already batched)
if COMPILE:                                           # as CompiledGraphBLT: compile block steps + cross-attention
    import torch._dynamo
    torch._dynamo.config.recompile_limit = 512
    torch._dynamo.config.cache_size_limit = 512
    _block_local = torch.compile(_block_local, dynamic=False)
    _block_global = torch.compile(_block_global, dynamic=False)
    _block_global_flash = torch.compile(_block_global_flash, dynamic=False)
    _cross = torch.compile(_cross_ref, dynamic=False)


class _PrefillOnly(GraphBLT):
    """GraphBLT.prefill (official forward + static buffers for one row) without capturing graphs."""

    def _capture(self):
        pass


class BatchedBLT:
    def __init__(self, prompts, steps):
        R, dev = len(prompts), "cuda"
        m = model
        for a in (ent, m.local_encoder, m.local_decoder, m.global_transformer):
            assert a.layers[0].attention.heads_per_group == 1
        # pass 1: patch count of every prompt (entropy model + patcher, as CachedBLT.prefill) -> global capacity G
        ngs = []
        for p in prompts:
            t = torch.tensor([p], device=dev)
            e = entropy_fn(ent(t)).to(torch.float32)
            pl, _ = patcher.patch(t, include_next_token=True, entropies=e, threshold=TH)
            ngs.append(int((pl[0] > 0).sum()) - 1)
        G = max(ngs) + steps + 8
        assert G <= GraphBLT.GMAX
        ga = m.global_transformer.layers[0].attention
        self.gk = torch.zeros(len(m.global_transformer.layers), R, G, ga.n_kv_heads, ga.head_dim,
                              dtype=next(m.parameters()).dtype, device=dev)
        self.gv = torch.zeros_like(self.gk)
        # pass 2: official-forward prefill one row at a time, global K/V copied straight into row r
        per, keep = [], ("ek", "ev", "lk", "lv", "dk", "dv", "buf", "cnt", "ng", "pos_t", "hist", "slots_s")
        for r, p in enumerate(prompts):
            g = _PrefillOnly(model, ent, patcher, TH)
            g.prefill(torch.tensor([p], device=dev))
            n = int(g.ng)
            assert n == ngs[r], (n, ngs[r])
            self.gk[:, r, :n] = g.gk[:, :n]; self.gv[:, r, :n] = g.gv[:, :n]
            row = {k: getattr(g, k) for k in keep}
            row["n_open"] = g.n_open_host
            if not per:
                self.W, self.f_ent, self.f_enc, self.f_dec, self.f_glob, self.pp = g.W, g.f_ent, g.f_enc, g.f_dec, g.f_glob, g.pp
            per.append(row)
            del g
            torch.cuda.empty_cache()
        assert all(int(r["pos_t"]) == int(per[0]["pos_t"]) for r in per), "rows must share the byte position"
        st = lambda name: torch.stack([r[name] for r in per], dim=1)          # [L, R, ...]
        self.ek, self.ev, self.lk, self.lv, self.dk, self.dv = (st(n) for n in ("ek", "ev", "lk", "lv", "dk", "dv"))
        self.buf = torch.cat([r["buf"] for r in per], dim=0)                   # R x PMAX x dim
        self.cnt = torch.cat([r["cnt"] for r in per])                          # R
        self.ng = torch.cat([r["ng"] for r in per])                            # R
        self.pos_t = per[0]["pos_t"].clone()                                   # 1 (shared)
        self.hist = torch.stack([r["hist"] for r in per])                      # R x ctx
        self.slots_s = torch.cat([r["slots_s"] for r in per], dim=0)           # R x k x dim
        self.n_open = [r["n_open"] for r in per]
        self.PMAX, self.G, self.R = GraphBLT.PMAX, G, R
        del per
        torch.cuda.empty_cache()
        self.rows = torch.arange(R, device=dev)
        self.ar_p = torch.arange(self.PMAX, device=dev)
        self.ar_g = torch.arange(G, device=dev)
        self.tok = torch.zeros(R, 1, dtype=torch.long, device=dev)
        self.flag = torch.zeros(R, dtype=torch.bool, device=dev)
        self.x = torch.zeros(R, 1, m.local_encoder.dim, dtype=self.buf.dtype, device=dev)
        self._capture()

    def _dec_slots(self, g):
        d = model.local_decoder
        return d.patch_embedding_projection(g).reshape(self.R, model.cross_attn_k, d.dim)

    def _a(self):
        m = model
        slot = self.pos_t % self.W
        h = ent.tok_embeddings(self.tok)
        f = self.f_ent.index_select(0, self.pos_t)
        for i, b in enumerate(ent.layers):
            h = _block_local(b, h, f, self.ek[i], self.ev[i], slot)
        e = entropy_fn(ent.output(ent.norm(h))).to(torch.float32)              # R x 1
        self.flag.copy_(e[:, 0] > TH)
        self.hist.copy_(torch.cat([self.hist[:, 1:], self.tok], dim=1))
        x = m.local_encoder.tok_embeddings(self.tok)
        vocab = m.encoder_hash_byte_group_vocab
        for j, g in enumerate(m.encoder_hash_byte_group_size):
            hid = (self.hist[:, -g:] * self.pp[g]).sum(-1) % vocab
            x = x + m.encoder_hash_tok_embedding[j](hid.view(self.R, 1))
        f = self.f_enc.index_select(0, self.pos_t)
        for i, b in enumerate(m.local_encoder.layers):
            x = _block_local(b, x, f, self.lk[i], self.lv[i], slot)
        self.buf.index_put_((self.rows, self.cnt), x[:, 0])
        self.cnt.add_(1)
        self.x.copy_(x)
        return self.flag

    def _b(self, any_patch):
        m = model
        if any_patch:
            enc = m.local_encoder
            valid = self.ar_p[None, :] < self.cnt[:, None]                       # R x PMAX
            pooled = self.buf.masked_fill(~valid[:, :, None], float("-inf")).amax(dim=1, keepdim=True)
            pe = enc.patch_embedding_projection(pooled).reshape(self.R, m.cross_attn_k, enc.dim)
            pe = pe + _cross(enc.cross_attn_layers[0], pe, self.buf, valid[:, None, None, :])
            g = pe.reshape(self.R, 1, -1)
            gmask = (self.ar_g[None, :] <= self.ng[:, None])[:, None, None, :]
            f = self.f_glob.index_select(0, self.ng)
            if GATTN == "flash":
                seqlens = (self.ng + 1).to(torch.int32)
                for i, b in enumerate(m.global_transformer.layers):
                    g = _block_global_flash(b, g, f, self.gk[i], self.gv[i], self.rows, self.ng, seqlens)
            else:
                for i, b in enumerate(m.global_transformer.layers):
                    g = _block_global(b, g, f, self.gk[i], self.gv[i], self.rows, self.ng, gmask)
            fl = self.flag
            self.slots_s.copy_(torch.where(fl[:, None, None], self._dec_slots(g), self.slots_s))
            self.ng.add_(fl.long())
            self.cnt.copy_(torch.where(fl, torch.zeros_like(self.cnt), self.cnt))
        dec = m.local_decoder
        slot = self.pos_t % self.W
        f = self.f_dec.index_select(0, self.pos_t)
        y = self.x
        for i, b in enumerate(dec.layers):
            y = y + _cross(dec.cross_attn_layers[i], y, self.slots_s, None)
            y = _block_local(b, y, f, self.dk[i], self.dv[i], slot)
        logits = dec.output(dec.norm(y)).float()[:, -1]
        self.pos_t.add_(1)
        return logits, logits.argmax(-1)

    def _capture(self):
        state = [self.ek, self.ev, self.lk, self.lv, self.dk, self.dv, self.gk, self.gv, self.buf, self.cnt,
                 self.ng, self.pos_t, self.hist, self.slots_s, self.flag, self.x]
        snap = [t.clone() for t in state]
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.inference_mode():
            for _ in range(2):
                self._a(); self._b(True); self._a(); self._b(False)
        torch.cuda.current_stream().wait_stream(s)
        for t, v in zip(state, snap):
            t.copy_(v)
        pool = torch.cuda.graph_pool_handle()
        self.ga, self.gb, self.b_out = torch.cuda.CUDAGraph(), {}, {}
        with torch.inference_mode():
            with torch.cuda.graph(self.ga, pool=pool):
                self.a_out = self._a()
            for bnd in (True, False):
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=pool):
                    self.b_out[bnd] = self._b(bnd)
                self.gb[bnd] = g
        for t, v in zip(state, snap):
            t.copy_(v)
        torch.cuda.synchronize()

    @torch.inference_mode()
    def step(self, toks_dev):
        self.tok.copy_(toks_dev)
        self.ga.replay()
        fl = self.a_out.tolist()                                               # sync 1: patch flags
        for r, f in enumerate(fl):
            self.n_open[r] = 0 if f else self.n_open[r] + 1
            assert self.n_open[r] < self.PMAX, "open patch longer than PMAX"
        k = sum(fl)
        self.gb[k > 0].replay()
        am = self.b_out[k > 0][1].tolist()                                     # sync 2: sampled bytes
        return am, fl, k


@torch.inference_mode()
def run_batch(batch, collect=False):
    dec = BatchedBLT([p for p, _ in batch], STEPS)
    cont = torch.tensor([c for _, c in batch], device="cuda")
    walls, ks, lgs, fls = [], [], [], []
    for i in range(STEPS - 1):
        torch.cuda.synchronize()
        t = time.perf_counter()
        am, fl, k = dec.step(cont[:, i:i + 1])
        walls.append((time.perf_counter() - t) * 1e3)
        ks.append(k)
        if collect:
            lgs.append(dec.b_out[k > 0][0].clone()); fls.append(fl)
    del dec
    torch.cuda.empty_cache()
    return dict(walls=walls, k=ks, logits=lgs, flags=fls)


@torch.inference_mode()
def run_bs1_ref(p, c):
    """batch-1 GraphBLT (eager blocks + CUDA graphs), the reference decoder of the paper's BLT latency."""
    g = GraphBLT(model, ent, patcher, TH)
    g.prefill(torch.tensor([p], device="cuda"))
    toks = torch.tensor([c], device="cuda")
    lgs, fl = [], []
    for i in range(STEPS - 1):
        lg, b = g.step(toks[:, i:i + 1])
        lgs.append(lg[0].clone()); fl.append(b)
    del g
    torch.cuda.empty_cache()
    return lgs, fl


if CHECK:
    batch = batches[0]
    ob = run_batch(batch, collect=True)
    rows = []
    for r, (p, c) in enumerate(batch):
        L1, f1 = run_bs1_ref(p, c)
        L1 = torch.stack(L1); Lb = torch.stack(ob["logits"])[:, r]
        rows.append({"max_abs": float((L1 - Lb).abs().max()),
                     "argmax_agree": float((L1.argmax(-1) == Lb.argmax(-1)).float().mean()),
                     "flags_equal": f1 == [x[r] for x in ob["flags"]],
                     "flag_agree": statistics.mean(int(a == x[r]) for a, x in zip(f1, ob["flags"]))})
    orv = run_batch(batch[::-1], collect=True)
    perm_equal = all(torch.equal(a, b.flip(0)) for a, b in zip(ob["logits"], orv["logits"]))
    orr = run_batch(batch, collect=True)                     # same order again: run-to-run nondeterminism
    rerun_equal = all(torch.equal(a, b) for a, b in zip(ob["logits"], orr["logits"]))
    d_rev = max(float((a - b.flip(0)).abs().max()) for a, b in zip(ob["logits"], orv["logits"]))
    d_rerun = max(float((a - b).abs().max()) for a, b in zip(ob["logits"], orr["logits"]))
    fl_rev = all(a == b[::-1] for a, b in zip(ob["flags"], orv["flags"]))
    print(f"[check] reversed rows: bitwise {perm_equal}, max|d| {d_rev:.4f}, flags equal {fl_rev}; "
          f"same-order rerun: bitwise {rerun_equal}, max|d| {d_rerun:.4f}", flush=True)
    res["check"] = {"rows": rows, "reverse_order_bitwise_equal": perm_equal, "reverse_max_abs": d_rev,
                    "reverse_flags_equal": fl_rev, "rerun_bitwise_equal": rerun_equal, "rerun_max_abs": d_rerun}
    print(f"[check] batched vs bs1 GraphBLT: argmax min {min(x['argmax_agree'] for x in rows):.4f} mean "
          f"{statistics.mean(x['argmax_agree'] for x in rows):.4f}, max|d| {max(x['max_abs'] for x in rows):.3f}, "
          f"patch flags equal {sum(x['flags_equal'] for x in rows)}/{len(rows)} (min agree "
          f"{min(x['flag_agree'] for x in rows):.4f}), reversed rows bitwise equal {perm_equal}", flush=True)

if TIMING:
    torch.cuda.reset_peak_memory_stats()
    run_batch(batches[0])                                                       # warm-up
    W, K_ = [], []
    for bt in batches:
        o = run_batch(bt)
        W += o["walls"]; K_ += o["k"]
    emitted = len(W) * B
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
    print(f"blt th={TH:.3f} B={B}: {d['ms_per_step']:.2f} ms/step (median {d['median_ms']:.2f}, p99 {d['p99_ms']:.2f}) "
          f"{d['agg_bytes_per_s']:.0f} B/s aggregate, {d['ms_per_byte_per_stream']:.2f} ms/byte per stream, "
          f"peak {d['peak_mem_gib']:.1f} GiB | global calls {d['trunk_call_rate']:.3f} of steps, "
          f"patch rate {d['boundary_rate']:.3f}, global step {d['ms_trunk_step']:.2f} / local step {d['ms_local_step']:.3f} ms",
          flush=True)

out = A.get("OUT") or os.environ.get("OUT")
if out:
    json.dump(res, open(out, "w"), indent=1)
