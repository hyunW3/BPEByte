"""Paper-protocol prefill (tab:throughput_1b) x {sync-free + CUDA graph, torch.compile, both}.

Protocol as bench_varlen_prefill.py: real DCLM, BPEByte 9 x 8192 B / Llama 4 x 4096 tok, bf16,
SDPA (trunk varlen: xformers BlockDiagonalCausalMask), loss included, no_grad, warmup 8 + 30 timed.

BPEByte variants, for trunk = fixed (3200, as trained) and varlen (packed real patches):
  eager      : the model's own code path (get_pool_mask + SimpleTransition.up with IndexedMatMul)
  syncfree   : same math without host syncs (the fast_decode.py recipe applied to prefill):
               - 1-level get_pool_mask: the boolean-index re-allocation is the identity -> skipped
               - IndexedMatMul's per-position `torch.where` loop (16 nonzero syncs) -> every byte of a
                 patch shares the patch vector, so project each patch through all 16 position
                 weights once and gather (patch row, position) per byte
  graph      : syncfree, captured once as a CUDA graph and replayed (static shapes for this batch)
  compile    : torch.compile of the eager path (graph breaks at the syncs / IndexedMatMul)
  compile+graph : torch.compile of syncfree, captured as a CUDA graph
Llama: eager, graph, compile, compile+graph of LMTransformer.forward.

  PYTHONPATH=<lingua> python apps/aunet/bench/bench_prefill_opt.py weights=ckpt|random
"""
import gc, json, os, statistics, sys

import torch
from omegaconf import OmegaConf
from xformers.ops import fmha

from lingua.args import dataclass_from_dict
from lingua.transformer import cross_entropy

A = dict(a.split("=", 1) for a in sys.argv[1:])
WEIGHTS = A.get("weights", "ckpt")
BSZ, SEQ = 9, 8192
WARM, ITERS = int(A.get("warmup", 8)), int(A.get("iters", 30))
VARIANTS = A.get("variants", "eager,syncfree,graph,compile,compile+graph").split(",")
TRUNKS = A.get("trunks", "fixed,varlen").split(",")
TEXT = os.environ.get("REAL_TEXT", "/path/to/workspace/AUNet/reports/bpb_windows.jsonl")
TOK = os.environ.get("AUNET_TOK", "/path/to/workspace/AUNet/tokenizer/llama3/tokenizer.model")
ROOT = os.environ.get("AUNET_CKPT_ROOT", "/path/to/workspace/AUNet/main/main/1.3B")
# family=aunet swaps in the AU-Net checkpoint: same 1-level hierarchy, regex word boundaries
CK_B = {"bpebyte": f"{ROOT}/bpebyte_br_greedy_root_1.3B/checkpoints/0000180000/consolidated",
        "aunet": f"{ROOT}/aunet2_1.3B/checkpoints/0000180000/consolidated"}[A.get("family", "bpebyte")]
CK_L = f"{ROOT}/llama_1.8B_paper/checkpoints/0000060000/consolidated"
big = ("\n".join(json.loads(l)["text"] for l in open(TEXT))).encode()
out = {"weights": WEIGHTS, "gpu": torch.cuda.get_device_name(), "bpebyte": {}, "llama": {}}


def timeit(fn):
    for _ in range(WARM):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(ITERS):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    global LAST
    LAST = ts
    return statistics.mean(ts)


def as_graph(fn):
    """Capture fn() (returns a tensor) once; return a replay callable and its static output."""
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(side)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        res = fn()
    return (lambda: (g.replay(), res)[1]), g


def measure(table, name, fn, use_graph):
    """Time `fn` (or its CUDA graph); record loss + ms; free graph memory afterwards."""
    torch._dynamo.reset()
    try:
        g = None
        if use_graph:
            fn, g = as_graph(fn)
        loss = float(fn())
        ms = timeit(fn)
        table[name] = {"ms": ms, "loss": loss, "ms_iters": LAST}
        print(f"  {name:<24} {ms:8.1f} ms   loss {loss:.5f}", flush=True)
    except Exception as e:  # report and keep going (e.g. OOM on 24 GB, capture limits)
        table[name] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
        print(f"  {name:<24} FAILED {table[name]['error']}", flush=True)
    finally:
        g = fn = None
        gc.collect()
        torch.cuda.empty_cache()


with torch.no_grad():
    # ------------------------------ BPEByte ------------------------------
    from apps.aunet.hierarchical import HierarchicalArgs, HierarchicalTransformer
    from apps.aunet.data.regex_cutting import RegexPool, RegexArgs

    cfg = OmegaConf.load(os.path.join(CK_B, "params.json"))
    margs = dataclass_from_dict(HierarchicalArgs, cfg.model, strict=False)
    margs.max_seqlens[0] = SEQ
    model = HierarchicalTransformer(margs)
    if WEIGHTS == "ckpt":
        model.load_state_dict(torch.load(os.path.join(CK_B, "consolidated.pth"), weights_only=True)["model"])
    else:
        model.init_weights()
    model = model.cuda().bfloat16().train()  # paper bench: training-path forward under no_grad
    ra = dataclass_from_dict(RegexArgs, cfg.data.regex, strict=False)
    ra.bpe_tokenizer_path = TOK
    pool = RegexPool(ra)
    pool._seg_cache = None
    rows = [list(big[i * SEQ:(i + 1) * SEQ]) for i in range(BSZ)]
    ids = torch.tensor(rows, device="cuda").clamp(max=257)
    lm = torch.tensor([list(pool.get_levels_mask(r)) for r in rows], device="cuda")
    tgt = torch.zeros_like(ids)
    tgt[:, :-1] = ids[:, 1:]

    enc, trans, trunk, dec = model.encoders[0], model.transitions[0], model.trunk, model.decoders[0]
    CAP, D = trunk.max_seqlen, trunk.dim
    assert len(model.encoders) == 1 and trans.indexed_matmul and trans.repeat
    masks, _, _ = model.get_pool_mask(lm.clone(), [enc.max_seqlen, CAP], return_idcs=False, force_first=True)
    nb = [int(n) for n in masks[0].sum(1).tolist()]          # CPU-known from the loader in practice
    flat_idx = torch.cat([torch.arange(n) + b * CAP for b, n in enumerate(nb)]).cuda()
    tok_idx = torch.cat([torch.arange(n) for n in nb]).cuda()
    row_start = torch.tensor([0] + nb[:-1]).cumsum(0).cuda()  # packed row offset of each sequence
    bd_mask = fmha.attn_bias.BlockDiagonalCausalMask.from_seqlens(nb)
    W16 = trans.indexed_linear.weight                          # [16, d_byte, d_trunk]
    MP = trans.max_pos
    W16_flat = W16.reshape(-1, W16.shape[-1])                  # [16*d_byte, d_trunk]
    lm_forced = lm.clone()
    lm_forced[:, 0] = 1
    pos_ar = torch.arange(SEQ, device="cuda").unsqueeze(0)
    print(f"BPEByte {WEIGHTS}: patches/row mean {sum(nb)/len(nb):.0f} max {max(nb)} cap {CAP}")

    def pool_mask_syncfree():
        m = lm_forced > 0
        return m & (m.cumsum(1) <= CAP)        # == get_pool_mask(..., force_first) for 1 level

    def up_syncfree(rows_mat, row_of_byte, idx, mask):
        """SimpleTransition.up (training branch) with IndexedMatMul done per patch row."""
        repeat_idx = mask.cumsum(1)
        repeat_idx = repeat_idx - repeat_idx[:, :1]
        position = (pos_ar - idx.gather(1, repeat_idx)) % MP
        xn = trans.up_norm(rows_mat) if hasattr(trans, "up_norm") else rows_mat     # [R, d_trunk]
        xi = trans.indexed_norm(xn) if hasattr(trans, "indexed_norm") else xn
        every = (xi @ W16_flat.t()).view(-1, W16.shape[1])                          # [R*16, d_byte]
        r = row_of_byte(repeat_idx)                                                  # [B, S] rows
        y_idx = every.index_select(0, (r * MP + position).reshape(-1))
        y_up = trans.trans_up(xn).index_select(0, r.reshape(-1))
        return (y_up + y_idx).view(BSZ, SEQ, -1)

    def trunk_rows(xd, kind):
        """Trunk output as a [rows, d] matrix + the byte->row map for up_syncfree."""
        if kind == "fixed":
            y = trunk(xd, attn_impl="sdpa").reshape(-1, D)
            return y, lambda ri: ri + torch.arange(BSZ, device="cuda").unsqueeze(1) * CAP
        packed = xd.reshape(-1, D).index_select(0, flat_idx).unsqueeze(0)
        y = trunk(packed, tok_idx=tok_idx, mask=bd_mask, attn_impl="fmha")[0]
        return y, lambda ri: ri + row_start.unsqueeze(1)

    def fwd_eager(kind):
        """The model's own path (as bench_varlen_prefill.forward)."""
        def f():
            x = model.embed_bytes(ids)
            mk, _, _ = model.get_pool_mask(lm.clone(), [enc.max_seqlen, CAP], return_idcs=False, force_first=True)
            res = enc(x, attn_impl="sdpa")
            x = trans.down(res, mk[0], enc.rope_embeddings.freqs_cis)
            if kind == "fixed":
                x = trunk(x, attn_impl="sdpa")
            else:
                p = x.reshape(-1, D).index_select(0, flat_idx).unsqueeze(0)
                y = trunk(p, tok_idx=tok_idx, mask=bd_mask, attn_impl="fmha")
                x = x.new_zeros(BSZ * CAP, D).index_copy_(0, flat_idx, y[0]).view_as(x)
            x = trans.up(x, res, mk[0], dec.rope_embeddings.freqs_cis)
            x = res + x if model.adding_residuals[0] else x
            return cross_entropy(model.vocab(model.vocab_norm(dec(x, attn_impl="sdpa"))), tgt)
        return f

    def fwd_syncfree(kind):
        def f():
            x = model.embed_bytes(ids)
            mask = pool_mask_syncfree()
            res = enc(x, attn_impl="sdpa")
            xd = trans.down(res, mask, enc.rope_embeddings.freqs_cis)     # sets trans.idx (argsort)
            rows_mat, row_of_byte = trunk_rows(xd, kind)
            x = up_syncfree(rows_mat, row_of_byte, trans.idx, mask)
            x = res + x if model.adding_residuals[0] else x
            return cross_entropy(model.vocab(model.vocab_norm(dec(x, attn_impl="sdpa"))), tgt)
        return f

    ref = float(model(ids, lm.clone(), tgt, tgt, attn_impl="sdpa")[0])
    out["bpebyte"]["model_forward_loss"] = ref
    print(f"  model.forward loss {ref:.5f}")
    for kind in (TRUNKS if A.get("bpebyte", "1") == "1" else []):
        print(f"[BPEByte trunk={kind}]")
        t = out["bpebyte"].setdefault(kind, {})
        for v in VARIANTS:
            base = fwd_eager(kind) if v in ("eager", "compile") else fwd_syncfree(kind)
            if v.startswith("compile"):
                base = torch.compile(base, dynamic=False)
            measure(t, v, base, use_graph=v.endswith("graph"))

    del model, enc, trans, trunk, dec, W16, W16_flat
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------ Llama ------------------------------
    from apps.main.transformer import LMTransformer, LMTransformerArgs
    from lingua.tokenizer import build_tokenizer
    lcfg = OmegaConf.load(os.path.join(CK_L, "params.json"))
    lmodel = LMTransformer(dataclass_from_dict(LMTransformerArgs, lcfg.model, strict=False))
    if WEIGHTS == "ckpt":
        lmodel.load_state_dict(torch.load(os.path.join(CK_L, "consolidated.pth"), weights_only=True)["model"])
    else:
        lmodel.init_weights()
    lmodel = lmodel.cuda().bfloat16().train()
    tk = build_tokenizer("tiktoken", TOK)
    toks = tk.encode(big.decode("utf-8", "ignore")[: 4 * 4096 * 6], add_bos=True, add_eos=False)
    L = 4096
    lids = torch.tensor([toks[i * L:(i + 1) * L] for i in range(4)], device="cuda")
    ltgt = torch.tensor([toks[i * L + 1:(i + 1) * L + 1] for i in range(4)], device="cuda")
    print("[Llama 4x4096]")
    for v in (A.get("llama_variants", "eager,graph,compile,compile+graph").split(",") if A.get("llama", "1") == "1" else []):
        f = lambda: lmodel(lids, ltgt, attn_impl="sdpa")
        if v.startswith("compile"):
            f = torch.compile(f, dynamic=False)
        measure(out["llama"], v, f, use_graph=v.endswith("graph"))

if os.environ.get("OUT"):
    json.dump(out, open(os.environ["OUT"], "w"), indent=1)
