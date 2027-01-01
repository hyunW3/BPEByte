"""KV-cached decoding for BLT-1B (official facebookresearch/blt code + released weights, unchanged).

The released code only has generate_nocache (entropy model + full forward over the prefix per byte).
This module decodes one byte per step with caches, reusing the official modules' weights:

  entropy model   14 blocks, 512-byte window          -> KV cache (window)
  local encoder   1 block, 512-byte window            -> KV cache (window) + hidden states of the open patch
  global          25 blocks over patches, causal      -> KV cache over completed patches
  local decoder   9 blocks, each with cross-attn to the 2 slots of its patch, 512-byte window -> KV cache

Dependency (official patcher, include_next_token=True as in generate_nocache): position p >= 2 starts a
patch iff entropy(p-1) > theta. Byte t predicts t+1 by cross-attending to the global output of patch
patch_id(t+1) - 1, i.e. the patch that contains t if t+1 starts a new patch, else the previous patch.
So per step for byte t: entropy step -> boundary(t+1) -> encoder step -> if boundary: pool + cross-attn
the open patch into a global input, global step, project for the decoder -> decoder step -> logits.

Prefill runs the official forward once on the prompt and records every attention layer's post-RoPE K/V
through the Attention.kv_cache hook of bytelatent.base_transformer.
"""
import torch
import torch.nn.functional as F

from bytelatent.base_transformer import apply_rotary_emb
from bytelatent.data.patcher import entropy as entropy_fn
from bytelatent.model.blt import compute_hash_embeddings
from bytelatent.model.utils import downsample


class _Rec:
    """Plugs into Attention.kv_cache: records post-RoPE K/V of a full forward, returns them unchanged."""

    def update(self, xk, xv, tok_idx):
        self.k, self.v = xk, xv
        return xk, xv


def _attach(layers):
    recs = []
    for b in layers:
        r = _Rec(); b.attention.kv_cache = r; recs.append(r)
    return recs


def _detach(layers):
    for b in layers:
        if hasattr(b.attention, "kv_cache"):
            del b.attention.kv_cache


class _Cache:
    def __init__(self, n_layers, length, heads, head_dim, dtype, device):
        self.k = torch.zeros(n_layers, length, heads, head_dim, dtype=dtype, device=device)
        self.v = torch.zeros_like(self.k)

    def load(self, recs, n):
        for i, r in enumerate(recs):
            self.k[i, :n] = r.k[0, :n]
            self.v[i, :n] = r.v[0, :n]


def _block_step(blk, x, pos, cache, li, window, freqs):
    """One TransformerBlock on one new position `pos` (x: 1 x 1 x dim), attention over the cache."""
    att = blk.attention
    xn = blk.attention_norm(x)
    q = att.wq(xn).view(1, 1, att.n_heads, att.head_dim)
    k = att.wk(xn).view(1, 1, att.n_kv_heads, att.head_dim)
    v = att.wv(xn).view(1, 1, att.n_kv_heads, att.head_dim)
    q, k = apply_rotary_emb(q, k, 1, freqs[pos:pos + 1])
    cache.k[li, pos] = k[0, 0]
    cache.v[li, pos] = v[0, 0]
    lo = 0 if window is None else max(0, pos - window + 1)
    K = cache.k[li, lo:pos + 1].unsqueeze(0)
    V = cache.v[li, lo:pos + 1].unsqueeze(0)
    if att.heads_per_group > 1:
        K = K.repeat_interleave(att.heads_per_group, dim=2); V = V.repeat_interleave(att.heads_per_group, dim=2)
    o = F.scaled_dot_product_attention(q.transpose(1, 2), K.transpose(1, 2), V.transpose(1, 2))
    h = x + att.wo(o.transpose(1, 2).reshape(1, 1, -1))
    return h + blk.feed_forward(blk.ffn_norm(h))


def _cross(ca, x, kv):
    """bytelatent CrossAttention.forward (returns x + attn) with every kv position visible, via SDPA."""
    b, s, _ = x.shape
    q = ca.wq(ca.cross_attn_norm_q(x)).view(b, s, ca.n_heads, ca.head_dim)
    kvn = ca.cross_attn_norm_kv(kv)
    k = ca.wk(kvn).view(b, kv.shape[1], ca.n_kv_heads, ca.head_dim)
    v = ca.wv(kvn).view(b, kv.shape[1], ca.n_kv_heads, ca.head_dim)
    o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    return x + ca.wo(o.transpose(1, 2).reshape(b, s, -1))


class CachedBLT:
    def __init__(self, model, ent, patcher, threshold, max_len=4104):
        self.m, self.ent, self.patcher, self.th = model, ent, patcher, threshold
        dev, dt = next(model.parameters()).device, next(model.parameters()).dtype
        enc, dec, glob = model.local_encoder, model.local_decoder, model.global_transformer
        a = lambda mod: mod.layers[0].attention
        self.ec = _Cache(len(ent.layers), max_len, a(ent).n_kv_heads, a(ent).head_dim, dt, dev)
        self.lc = _Cache(len(enc.layers), max_len, a(enc).n_kv_heads, a(enc).head_dim, dt, dev)
        self.dc = _Cache(len(dec.layers), max_len, a(dec).n_kv_heads, a(dec).head_dim, dt, dev)
        self.gc = _Cache(len(glob.layers), max_len, a(glob).n_kv_heads, a(glob).head_dim, dt, dev)
        self.f_ent = ent.rope_embeddings.freqs_cis
        self.f_enc, self.f_dec = enc.rope.freqs_cis, dec.rope.freqs_cis
        self.f_glob = glob.rope_embeddings.freqs_cis
        self.wl, self.we = enc.sliding_window, ent.sliding_window
        self.hash_ctx = max(model.encoder_hash_byte_group_size)

    # ---------------- prefill: official forward, record K/V ----------------
    @torch.inference_mode()
    def prefill(self, tokens):
        """tokens: 1 x T (BOS + prompt). Returns the official logits of the last position."""
        m, ent = self.m, self.ent
        T = tokens.shape[1]
        recs = _attach(ent.layers)
        scores = ent(tokens)
        _detach(ent.layers)
        self.ec.load(recs, T)
        e = entropy_fn(scores).to(torch.float32)
        pl, _ = self.patcher.patch(tokens, include_next_token=True, entropies=e, threshold=self.th)
        lens = pl[0][pl[0] > 0].tolist()
        assert sum(lens) == T + 1
        P = len(lens)
        stash = {}
        enc_fwd, glob_fwd = m.local_encoder.forward, m.global_transformer.forward

        def enc_hook(*a, **k):
            o = enc_fwd(*a, **k); stash["h_enc"] = o[0][0]; return o

        def glob_hook(*a, **k):
            o = glob_fwd(*a, **k); stash["g"] = o[0]; return o
        m.local_encoder.forward, m.global_transformer.forward = enc_hook, glob_hook
        rl, rg, rd = _attach(m.local_encoder.layers), _attach(m.global_transformer.layers), _attach(m.local_decoder.layers)
        try:
            logits = m(tokens, patch_lengths=pl)
        finally:
            m.local_encoder.forward, m.global_transformer.forward = enc_fwd, glob_fwd
            for L in (m.local_encoder.layers, m.global_transformer.layers, m.local_decoder.layers):
                _detach(L)
        self.lc.load(rl, T); self.dc.load(rd, T)
        self.gc.load(rg, P - 1)                        # completed patches 0..P-2; patch P-1 is still open
        self.n_glob = P - 1
        open_start = sum(lens[:-1])                    # first position of the open patch (may be T)
        self.open = [stash["h_enc"][:, j:j + 1] for j in range(open_start, T)]
        self.slots = self._dec_slots(stash["g"][:, P - 2:P - 1])
        self.toks = tokens[0, max(0, T - self.hash_ctx):].clone()
        self.pos = T
        return logits[:, -1]

    def _dec_slots(self, g):
        d = self.m.local_decoder
        return d.patch_embedding_projection(g).reshape(1, self.m.cross_attn_k, d.dim)

    # ---------------- one byte ----------------
    @torch.inference_mode()
    def step(self, tok):
        """tok: 1 x 1 token at position self.pos. Returns (logits 1 x V float, boundary_next bool)."""
        m, ent, p = self.m, self.ent, self.pos
        # entropy model -> does p+1 start a patch?
        h = ent.tok_embeddings(tok)
        for i, b in enumerate(ent.layers):
            h = _block_step(b, h, p, self.ec, i, self.we, self.f_ent)
        e = entropy_fn(ent.output(ent.norm(h))).to(torch.float32)
        boundary = bool((e[0, 0] > self.th).item()) or p + 1 < 2
        # local encoder (hash n-gram embeddings need the last 8 bytes)
        self.toks = torch.cat([self.toks, tok[0]])[-self.hash_ctx:]
        emb = compute_hash_embeddings(
            local_encoder_tokens=self.toks[None], local_encoder=m.local_encoder,
            encoder_hash_tok_embedding=m.encoder_hash_tok_embedding,
            encoder_hash_byte_group_nb_functions=m.encoder_hash_byte_group_nb_functions,
            encoder_hash_byte_group_size=m.encoder_hash_byte_group_size,
            encoder_hash_byte_group_vocab=m.encoder_hash_byte_group_vocab)[:, -1:]
        x = emb
        for i, b in enumerate(m.local_encoder.layers):
            x = _block_step(b, x, p, self.lc, i, self.wl, self.f_enc)
        self.open.append(x)
        # patch complete -> global step
        if boundary:
            hb = torch.cat(self.open, dim=1)                              # 1 x n x 1024
            enc = m.local_encoder
            pe = downsample(hb, 1, patch_ids=torch.zeros(1, hb.shape[1], dtype=torch.long, device=hb.device),
                            downsampling_by_pooling=enc.downsampling_by_pooling, patch_size=enc.patch_size)
            pe = enc.patch_embedding_projection(pe).reshape(1, m.cross_attn_k, enc.dim)
            pe = pe + _cross(enc.cross_attn_layers[0], pe, hb)
            g = pe.reshape(1, 1, -1)
            c = self.n_glob
            for i, b in enumerate(m.global_transformer.layers):
                g = _block_step(b, g, c, self.gc, i, None, self.f_glob)
            self.n_glob += 1
            self.slots = self._dec_slots(g)
            self.open = []
        # local decoder
        y = x
        dec = m.local_decoder
        for i, b in enumerate(dec.layers):
            y = y + _cross(dec.cross_attn_layers[i], y, self.slots)
            y = _block_step(b, y, p, self.dc, i, self.wl, self.f_dec)
        logits = dec.output(dec.norm(y)).float()
        self.pos += 1
        return logits[:, -1], boundary
