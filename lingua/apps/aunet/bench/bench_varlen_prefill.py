"""Paper-protocol forward latency (Table tab:throughput_1b) with the BPEByte trunk run three ways.

Protocol (as bench_model_forward / the paper): real DCLM text, byte models 9 x 8192 B, Llama
4 x 4096 tokens (~72 KiB each), bf16, eager SDPA, forward incl. loss under no_grad, warmup 8 +
30 timed iterations (CUDA events).

Trunk variants (encoder/decoder untouched, SDPA):
  fixed  : the model as trained - MaxSumMask pads every row to max_seqlens[1] = 3200 positions
  dynpad : trunk sees only the first max_b(n_b) positions (largest patch count in the batch), SDPA
  varlen : real patches of all rows packed into one sequence, xformers BlockDiagonalCausalMask
           (= flash/cutlass varlen attention), per-row RoPE positions via tok_idx
Filler positions sit AFTER a row's real patches and attention is causal, so real patch outputs -
and therefore the loss - are unchanged; the script checks it.

  PYTHONPATH=<lingua> python apps/aunet/bench/bench_varlen_prefill.py weights=random|ckpt [llama=1]
"""
import json, os, statistics, sys

import torch
from omegaconf import OmegaConf
from xformers.ops import fmha

from lingua.args import dataclass_from_dict
from lingua.transformer import cross_entropy

A = dict(a.split("=", 1) for a in sys.argv[1:])
WEIGHTS = A.get("weights", "random")
BSZ, SEQ = int(A.get("bsz", 9)), int(A.get("seq", 8192))
WARM, ITERS = int(A.get("warmup", 8)), int(A.get("iters", 30))
TEXT = os.environ.get("REAL_TEXT", "/path/to/workspace/AUNet/reports/bpb_windows.jsonl")
TOK = os.environ.get("AUNET_TOK", "/path/to/workspace/AUNet/tokenizer/llama3/tokenizer.model")
ROOT = "/path/to/workspace/AUNet/main/main/1.3B"
CK_B = f"{ROOT}/bpebyte_br_greedy_root_1.3B/checkpoints/0000180000/consolidated"
CK_L = f"{ROOT}/llama_1.8B_paper/checkpoints/0000060000/consolidated"
os.environ.setdefault("TOKENIZER_PATH", TOK)
big = ("\n".join(json.loads(l)["text"] for l in open(TEXT))).encode()


def timeit(fn):
    with torch.no_grad():
        for _ in range(WARM):
            fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(ITERS):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record(); fn(); e.record(); torch.cuda.synchronize()
            ts.append(s.elapsed_time(e))
    return statistics.mean(ts), statistics.median(ts)


out = {"weights": WEIGHTS, "gpu": torch.cuda.get_device_name(), "protocol": f"warmup {WARM} + {ITERS}, bf16, sdpa"}

# ------------------------------ BPEByte ------------------------------
from apps.aunet.hierarchical import HierarchicalArgs, HierarchicalTransformer
from apps.aunet.data.regex_cutting import RegexPool, RegexArgs

cfg = OmegaConf.load(os.path.join(CK_B, "params.json"))
margs = dataclass_from_dict(HierarchicalArgs, cfg.model, strict=False)
margs.max_seqlens[0] = SEQ
model = HierarchicalTransformer(margs)
if WEIGHTS == "ckpt":
    sd = torch.load(os.path.join(CK_B, "consolidated.pth"), weights_only=True)["model"]
    model.load_state_dict(sd)
    del sd
else:
    model.init_weights()
model = model.cuda().bfloat16()
model.train()  # as bench_model_forward (paper): training-path forward under no_grad
ra = dataclass_from_dict(RegexArgs, cfg.data.regex, strict=False)
ra.bpe_tokenizer_path = TOK
pool = RegexPool(ra)
pool._seg_cache = None

rows = [list(big[i * SEQ:(i + 1) * SEQ]) for i in range(BSZ)]
lms = [list(pool.get_levels_mask(r)) for r in rows]
ids = torch.tensor(rows, device="cuda").clamp(max=257)
lm = torch.tensor(lms, device="cuda")
tgt = torch.zeros_like(ids)
tgt[:, :-1] = ids[:, 1:]

enc, trans, trunk, dec = model.encoders[0], model.transitions[0], model.trunk, model.decoders[0]
CAP = trunk.max_seqlen
with torch.no_grad():
    masks, _, _ = model.get_pool_mask(lm.clone(), [enc.max_seqlen, CAP], return_idcs=False, force_first=True)
# per-row patch counts: known on the CPU from the data loader's level mask in a real pipeline
nb = [int(n) for n in masks[0].sum(1).tolist()]
LMAX = max(nb)
flat_idx = torch.cat([torch.arange(n) + b * CAP for b, n in enumerate(nb)]).cuda()
tok_idx = torch.cat([torch.arange(n) for n in nb]).cuda()
bd_mask = fmha.attn_bias.BlockDiagonalCausalMask.from_seqlens(nb)
print(f"BPEByte {WEIGHTS}: patches/row {nb} (mean {sum(nb)/len(nb):.0f}, max {LMAX}, cap {CAP})")


def run_trunk(x, variant):
    if variant == "fixed":
        return trunk(x, attn_impl="sdpa")
    if variant == "dynpad":
        y = trunk(x[:, :LMAX].contiguous(), attn_impl="sdpa")
        return torch.nn.functional.pad(y, (0, 0, 0, CAP - LMAX))
    packed = x.reshape(-1, x.size(-1)).index_select(0, flat_idx).unsqueeze(0)
    y = trunk(packed, tok_idx=tok_idx, mask=bd_mask, attn_impl="fmha")
    return x.new_zeros(BSZ * CAP, x.size(-1)).index_copy_(0, flat_idx, y[0]).view_as(x)


def forward(variant):
    """HierarchicalTransformer.forward (standard 1-level path), trunk swapped per variant."""
    x = model.embed_bytes(ids)
    mk, _, _ = model.get_pool_mask(lm.clone(), [enc.max_seqlen, CAP], return_idcs=False, force_first=True)
    res = enc(x, attn_impl="sdpa")
    x = trans.down(res, mk[0], enc.rope_embeddings.freqs_cis)
    x = run_trunk(x, variant)
    x = trans.up(x, res, mk[0], dec.rope_embeddings.freqs_cis)
    if model.adding_residuals[0]:
        x = res + x
    x = dec(x, attn_impl="sdpa")
    return cross_entropy(model.vocab(model.vocab_norm(x)), tgt)


with torch.no_grad():
    ref_loss = float(model(ids, lm.clone(), tgt, tgt, attn_impl="sdpa")[0])
    out["bpebyte"] = {"patches_per_row": nb, "model_forward_loss": ref_loss}
    print(f"  model.forward loss (sdpa) {ref_loss:.5f}")
    for v in ["fixed", "dynpad", "varlen"]:
        out["bpebyte"][f"loss_{v}"] = float(forward(v))
mean_ms, med_ms = timeit(lambda: model(ids, lm.clone(), tgt, tgt, attn_impl="sdpa"))
out["bpebyte"]["model_forward_ms"] = mean_ms
print(f"  model.forward             {mean_ms:8.1f} ms (median {med_ms:.1f})")
for v in ["fixed", "dynpad", "varlen"]:
    m, md = timeit(lambda: forward(v))
    out["bpebyte"][f"{v}_ms"] = m
    print(f"  trunk={v:<7} loss {out['bpebyte'][f'loss_{v}']:.5f}   {m:8.1f} ms (median {md:.1f})  "
          f"{m / (BSZ * SEQ / 1024):.2f} ms/KiB", flush=True)

del model, enc, trans, trunk, dec
torch.cuda.empty_cache()

# ------------------------------ Llama ------------------------------
if A.get("llama", "1") == "1":
    from apps.main.transformer import LMTransformer, LMTransformerArgs
    from lingua.tokenizer import build_tokenizer
    lcfg = OmegaConf.load(os.path.join(CK_L, "params.json"))
    largs = dataclass_from_dict(LMTransformerArgs, lcfg.model, strict=False)
    lmodel = LMTransformer(largs)
    if WEIGHTS == "ckpt":
        lmodel.load_state_dict(torch.load(os.path.join(CK_L, "consolidated.pth"), weights_only=True)["model"])
    else:
        lmodel.init_weights()
    lmodel = lmodel.cuda().bfloat16()
    lmodel.train()
    tk = build_tokenizer("tiktoken", TOK)
    toks = tk.encode(big.decode("utf-8", "ignore")[: 4 * 4096 * 6], add_bos=True, add_eos=False)
    L = 4096
    lids = torch.tensor([toks[i * L:(i + 1) * L] for i in range(4)], device="cuda")
    ltgt = torch.tensor([toks[i * L + 1:(i + 1) * L + 1] for i in range(4)], device="cuda")
    kib = len(tk.decode(toks[:4 * L]).encode()) / 1024
    try:
        m, md = timeit(lambda: lmodel(lids, ltgt, attn_impl="sdpa"))
        note = "4x4096 in one forward"
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        m2, md2 = timeit(lambda: lmodel(lids[:2], ltgt[:2], attn_impl="sdpa"))
        m, md, note = 2 * m2, 2 * md2, "2 x (2x4096) — 4x4096 OOMs on 24 GB (fp32 log-softmax over 128k vocab)"
    with torch.no_grad():
        out["llama"] = {"ms": m, "kib": kib, "note": note, "loss": float(lmodel(lids[:1], ltgt[:1], attn_impl="sdpa"))}
    print(f"Llama {WEIGHTS}: {m:8.1f} ms (median {md:.1f}) for {kib:.1f} KiB text  [{note}]  {m / kib:.2f} ms/KiB")

if os.environ.get("OUT"):
    json.dump(out, open(os.environ["OUT"], "w"), indent=1)
