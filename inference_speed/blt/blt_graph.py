"""CUDA-graph version of blt_cached.CachedBLT (same math, static shapes).

After the official-forward prefill of CachedBLT, the caches are moved into static buffers:
  entropy / local encoder / local decoder: ring buffers of the 512-byte window (slot = pos % 512; the prompt is
      longer than 512 bytes, so every slot always holds one of the last 512 positions);
  global: GMAX patch slots with a validity mask; open patch: PMAX byte slots with a count;
  position, patch count and the last 8 tokens (hash n-grams) live on the GPU.
Each byte runs three graphs, as for H-Net:
  A  = entropy step (-> boundary flag) + hash embeddings + local encoder step (append to the open patch)
  host reads the boundary flag (sync 1)
  B1 = pool + cross-attn the open patch -> global step -> decoder slots -> local decoder -> logits, argmax
  B0 = local decoder -> logits, argmax
  host reads argmax (sync 2)
"""
import torch
import torch.nn.functional as F

from bytelatent.base_transformer import apply_rotary_emb
from bytelatent.data.patcher import entropy as entropy_fn
from bytelatent.model.blt import primes
from blt_cached import CachedBLT


def _ring_from(cache, n_layers, T, W):
    k = torch.zeros(n_layers, W, *cache.k.shape[2:], dtype=cache.k.dtype, device=cache.k.device)
    v = torch.zeros_like(k)
    pos = torch.arange(T - W, T, device=k.device)
    k[:, pos % W] = cache.k[:, T - W:T]
    v[:, pos % W] = cache.v[:, T - W:T]
    return k, v


def _attn_step(att, xn, pos_t, kc, vc, slot_t, freqs, mask=None):
    q = att.wq(xn).view(1, 1, att.n_heads, att.head_dim)
    k = att.wk(xn).view(1, 1, att.n_kv_heads, att.head_dim)
    v = att.wv(xn).view(1, 1, att.n_kv_heads, att.head_dim)
    q, k = apply_rotary_emb(q, k, 1, freqs.index_select(0, pos_t))
    kc.index_copy_(0, slot_t, k[0]); vc.index_copy_(0, slot_t, v[0])
    o = F.scaled_dot_product_attention(q.transpose(1, 2), kc[None].transpose(1, 2), vc[None].transpose(1, 2),
                                       attn_mask=mask)
    return att.wo(o.transpose(1, 2).reshape(1, 1, -1))


def _block(blk, x, pos_t, kc, vc, slot_t, freqs, mask=None):
    h = x + _attn_step(blk.attention, blk.attention_norm(x), pos_t, kc, vc, slot_t, freqs, mask)
    return h + blk.feed_forward(blk.ffn_norm(h))


def _cross(ca, x, kv, mask=None):
    b, s, _ = x.shape
    q = ca.wq(ca.cross_attn_norm_q(x)).view(b, s, ca.n_heads, ca.head_dim)
    kvn = ca.cross_attn_norm_kv(kv)
    k = ca.wk(kvn).view(b, kv.shape[1], ca.n_kv_heads, ca.head_dim)
    v = ca.wv(kvn).view(b, kv.shape[1], ca.n_kv_heads, ca.head_dim)
    o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask)
    return x + ca.wo(o.transpose(1, 2).reshape(b, s, -1))


class GraphBLT(CachedBLT):
    GMAX, PMAX = 1536, 256

    def prefill(self, tokens):
        logits = super().prefill(tokens)
        m, T, dev = self.m, tokens.shape[1], tokens.device
        W = self.wl; assert self.we == W and T >= W
        self.W = W
        self.ek, self.ev = _ring_from(self.ec, len(self.ent.layers), T, W)
        self.lk, self.lv = _ring_from(self.lc, len(m.local_encoder.layers), T, W)
        self.dk, self.dv = _ring_from(self.dc, len(m.local_decoder.layers), T, W)
        G = self.gc
        self.gk = torch.zeros(G.k.shape[0], self.GMAX, *G.k.shape[2:], dtype=G.k.dtype, device=dev)
        self.gv = torch.zeros_like(self.gk)
        self.gk[:, :self.n_glob] = G.k[:, :self.n_glob]; self.gv[:, :self.n_glob] = G.v[:, :self.n_glob]
        del self.ec, self.lc, self.dc, self.gc
        self.buf = torch.zeros(1, self.PMAX, m.local_encoder.dim, dtype=self.gk.dtype, device=dev)
        n_open = len(self.open)
        if n_open:
            self.buf[:, :n_open] = torch.cat(self.open, dim=1)
        self.n_open_host = n_open
        self.cnt = torch.tensor([n_open], device=dev)
        self.ng = torch.tensor([self.n_glob], device=dev)
        self.pos_t = torch.tensor([T], device=dev)
        self.tok = torch.zeros(1, 1, dtype=torch.long, device=dev)
        self.hist = torch.zeros(self.hash_ctx, dtype=torch.long, device=dev)
        self.hist[-len(self.toks):] = self.toks
        self.slots_s = self.slots.clone()
        self.ar_g = torch.arange(self.GMAX, device=dev)
        self.ar_p = torch.arange(self.PMAX, device=dev)
        # hash n-gram prime powers, computed exactly as bytelatent.model.blt.rolling_polynomial_hash
        self.pp = {}
        for g in m.encoder_hash_byte_group_size:
            prime = torch.tensor(primes[0], dtype=torch.int64, device=dev)
            self.pp[g] = torch.stack([prime ** i for i in range(g)])
        assert m.encoder_hash_byte_group_nb_functions == 1
        self._capture()
        return logits

    # ---------------- graph bodies ----------------
    def _a(self):
        m, ent = self.m, self.ent
        slot = self.pos_t % self.W
        h = ent.tok_embeddings(self.tok)
        for i, b in enumerate(ent.layers):
            h = _block(b, h, self.pos_t, self.ek[i], self.ev[i], slot, self.f_ent)
        e = entropy_fn(ent.output(ent.norm(h))).to(torch.float32)
        self.flag = (e[0, 0] > self.th)
        self.hist.copy_(torch.cat([self.hist[1:], self.tok[0]]))
        x = m.local_encoder.tok_embeddings(self.tok)
        vocab = m.encoder_hash_byte_group_vocab
        for j, g in enumerate(m.encoder_hash_byte_group_size):
            hid = (self.hist[-g:] * self.pp[g]).sum() % vocab
            x = x + m.encoder_hash_tok_embedding[j](hid.view(1, 1))
        for i, b in enumerate(m.local_encoder.layers):
            x = _block(b, x, self.pos_t, self.lk[i], self.lv[i], slot, self.f_enc)
        self.buf.index_copy_(1, self.cnt, x)
        self.cnt.add_(1)
        self.x = x
        return self.flag

    def _b(self, boundary):
        m = self.m
        if boundary:
            enc = m.local_encoder
            valid = (self.ar_p < self.cnt)                                   # PMAX
            pooled = self.buf.masked_fill(~valid[None, :, None], float("-inf")).amax(dim=1, keepdim=True)
            pe = enc.patch_embedding_projection(pooled).reshape(1, m.cross_attn_k, enc.dim)
            pe = pe + _cross(enc.cross_attn_layers[0], pe, self.buf, mask=valid[None, None, None, :])
            g = pe.reshape(1, 1, -1)
            gmask = (self.ar_g <= self.ng)[None, None, None, :]
            for i, b in enumerate(m.global_transformer.layers):
                g = _block(b, g, self.ng, self.gk[i], self.gv[i], self.ng, self.f_glob, gmask)
            self.slots_s.copy_(self._dec_slots(g))
            self.ng.add_(1)
            self.cnt.zero_()
        dec = m.local_decoder
        slot = self.pos_t % self.W
        y = self.x
        for i, b in enumerate(dec.layers):
            y = y + _cross(dec.cross_attn_layers[i], y, self.slots_s)
            y = _block(b, y, self.pos_t, self.dk[i], self.dv[i], slot, self.f_dec)
        logits = dec.output(dec.norm(y)).float()[:, -1]
        self.pos_t.add_(1)
        return logits, logits.argmax(-1)

    def _capture(self):
        state = [self.ek, self.ev, self.lk, self.lv, self.dk, self.dv, self.gk, self.gv, self.buf, self.cnt,
                 self.ng, self.pos_t, self.hist, self.slots_s]
        snap = [t.clone() for t in state]
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.inference_mode():
            for _ in range(2):
                self._a(); self._b(True); self._a(); self._b(False)
        torch.cuda.current_stream().wait_stream(s)
        for t, v in zip(state, snap):
            t.copy_(v)
        pool = torch.cuda.graph_pool_handle()
        self.ga, self.gb = torch.cuda.CUDAGraph(), {}
        with torch.inference_mode():
            with torch.cuda.graph(self.ga, pool=pool):
                self.a_out = self._a()
            self.b_out = {}
            for bnd in (True, False):
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=pool):
                    self.b_out[bnd] = self._b(bnd)
                self.gb[bnd] = g
        for t, v in zip(state, snap):
            t.copy_(v)
        torch.cuda.synchronize()

    @torch.inference_mode()
    def step(self, tok):
        self.tok.copy_(tok)
        self.ga.replay()
        b = bool(self.a_out.item())
        self.n_open_host = 0 if b else self.n_open_host + 1
        assert self.n_open_host < self.PMAX, "open patch longer than PMAX"
        self.gb[b].replay()
        return self.b_out[b][0], b


class CompiledGraphBLT(GraphBLT):
    """GraphBLT with every Transformer block step and cross-attention compiled by torch.compile (inductor
    fusion) before CUDA-graph capture. The hash n-gram embedding stays eager (inductor fails on its int64 ops)."""

    def _capture(self):
        import sys
        import torch._dynamo
        torch._dynamo.config.recompile_limit = 512
        torch._dynamo.config.cache_size_limit = 512
        mod = sys.modules[__name__]
        if not getattr(mod, "_compiled", False):
            mod._block = torch.compile(mod._block, dynamic=False)
            mod._cross = torch.compile(mod._cross, dynamic=False)
            mod._compiled = True
        super()._capture()
