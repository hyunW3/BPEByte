"""BPEByte 1.3B prefill (forward) breakdown on real DCLM text.

Times (CUDA events) each stage of HierarchicalTransformer.forward, the CPU OnlineBPE mask build,
and trunk variants: fixed-pad 3200 (current), dynamic pad to batch max, packed varlen (xformers
BlockDiagonalCausalMask), i.e. what "variable-length attention in the trunk" would buy.
Run from lingua/: python -m apps.aunet.bench.bench_prefill_breakdown [bsz=9] [seq=8192]
"""
import json, sys, time, statistics, os
import torch
from omegaconf import OmegaConf
from xformers.ops import fmha
from apps.aunet.hierarchical import HierarchicalArgs, HierarchicalTransformer
from apps.aunet.data.data import DataArgs
from apps.aunet.data.regex_cutting import RegexPool

args = dict(a.split("=") for a in sys.argv[1:])
BSZ = int(args.get("bsz", 9)); SEQ = int(args.get("seq", 8192)); IT = int(args.get("iters", 10))
CFG = "apps/aunet/configs/bpebyte_root_greedy_1.3B_b200.yaml"
TEXT = os.environ.get("REAL_TEXT", "/path/to/workspace/AUNet/reports/bpb_windows.jsonl")
TOK = os.environ.get("AUNET_TOK", "/path/to/workspace/AUNet/tokenizer/llama3/tokenizer.model")

fc = OmegaConf.load(CFG)
ma = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(HierarchicalArgs()), fc.model))
da = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(DataArgs()), fc.data))
ma.vocab_size = 258; ma.max_seqlens[0] = SEQ; ma.patch_read_delay = 0
da.regex.bpe_tokenizer_path = TOK

# ---------------- CPU: OnlineBPE mask build ----------------
pool = RegexPool(da.regex); pool._seg_cache = None
big = ("\n".join(json.loads(l)["text"] for l in open(TEXT))).encode()
rows = [list(big[i * SEQ:(i + 1) * SEQ]) for i in range(BSZ)]
_ = pool.get_levels_mask(rows[0])  # build trie
ts = []
for _r in range(3):
    t = time.perf_counter(); lms = [list(pool.get_levels_mask(r)) for r in rows]; ts.append(time.perf_counter() - t)
cpu_ms = min(ts) * 1e3
npatch = [sum(1 for x in m if x > 0) + (0 if m[0] > 0 else 1) for m in lms]
print(f"CPU OnlineBPE mask ({BSZ}x{SEQ} B): {cpu_ms:.1f} ms  = {cpu_ms/(BSZ*SEQ/1024):.3f} ms/KiB")
print(f"patches/row: {npatch}  mean {statistics.mean(npatch):.0f}  max {max(npatch)}  trunk cap {ma.max_seqlens[1]}")

# ---------------- GPU ----------------
torch.manual_seed(0)
model = HierarchicalTransformer(ma).cuda().to(torch.bfloat16); model.init_weights(); model.eval()
ids = torch.tensor(rows, device="cuda").clamp(max=257)
lm = torch.tensor(lms, device="cuda")
tgt = torch.randint(0, 258, ids.shape, device="cuda")
enc, trans, dec, trunk = model.encoders[0], model.transitions[0], model.decoders[0], model.trunk

def ev():
    return torch.cuda.Event(enable_timing=True)

@torch.inference_mode()
def staged(attn_enc, attn_trunk):
    T = {}
    e = [ev() for _ in range(8)]
    e[0].record()
    x = model.embed_bytes(ids)
    masks, _, _ = model.get_pool_mask(lm.clone(), [enc.max_seqlen, trunk.max_seqlen], return_idcs=False, force_first=True)
    e[1].record()
    x = enc(x, attn_impl=attn_enc); res = x
    e[2].record()
    x = trans.down(x, masks[0], enc.rope_embeddings.freqs_cis)
    e[3].record()
    x = trunk(x, attn_impl=attn_trunk)
    e[4].record()
    x = trans.up(x, res, masks[0], dec.rope_embeddings.freqs_cis); x = res + x if model.adding_residuals[0] else x
    e[5].record()
    x = dec(x, attn_impl=attn_enc)
    e[6].record()
    logits = model.vocab(model.vocab_norm(x)); loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1).float(), tgt.flatten())
    e[7].record(); torch.cuda.synchronize()
    names = ["embed+poolmask", "encoder", "down", "trunk", "up", "decoder", "head+loss"]
    return {n: e[i].elapsed_time(e[i + 1]) for i, n in enumerate(names)}

def bench(fn, it=IT, warm=3):
    for _ in range(warm): fn()
    torch.cuda.synchronize()
    out = [fn() for _ in range(it)]
    if isinstance(out[0], dict):
        return {k: statistics.median(o[k] for o in out) for k in out[0]}
    return statistics.median(out)

@torch.inference_mode()
def full(attn):
    s, e = ev(), ev(); s.record()
    model(ids, lm.clone(), tgt, tgt, attn_impl=attn); e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e)

res = {}
for attn in ["sdpa", "fmha"]:
    res[f"full_{attn}"] = bench(lambda: full(attn))
    res[f"stages_{attn}"] = bench(lambda: staged(attn, attn))
    st = res[f"stages_{attn}"]
    print(f"\n[{attn}] full forward {res[f'full_{attn}']:.1f} ms  (stage sum {sum(st.values()):.1f})")
    for k, v in st.items():
        print(f"   {k:<15} {v:8.1f} ms  {100*v/sum(st.values()):5.1f}%")

# ---------------- trunk variants ----------------
D = trunk.dim if hasattr(trunk, "dim") else 2048
L_cap, L_max, L_sum = ma.max_seqlens[1], max(npatch), sum(npatch)

@torch.inference_mode()
def trunk_time(B, L, attn, mask=None, tok_idx=None):
    x = torch.randn(B, L, 2048, device="cuda", dtype=torch.bfloat16)
    def f():
        s, e = ev(), ev(); s.record()
        trunk(x, attn_impl=attn, mask=mask, tok_idx=tok_idx); e.record(); torch.cuda.synchronize()
        return s.elapsed_time(e)
    return bench(f)

print(f"\nTrunk variants (positions: fixed {BSZ}x{L_cap}={BSZ*L_cap}, dyn-pad {BSZ}x{L_max}={BSZ*L_max}, packed {L_sum})")
tv = {}
for attn in ["sdpa", "fmha"]:
    tv[f"fixed_{attn}"] = trunk_time(BSZ, L_cap, attn)
    tv[f"dynpad_{attn}"] = trunk_time(BSZ, L_max, attn)
bd = fmha.attn_bias.BlockDiagonalCausalMask.from_seqlens(npatch)
tok_idx = torch.cat([torch.arange(n) for n in npatch]).cuda()
# BaseTransformer slices freq_cis by max_seqlen positions via tok_idx; positions < 3200 so table suffices
tv["packed_varlen_fmha"] = trunk_time(1, L_sum, "fmha", mask=bd, tok_idx=tok_idx)
for k, v in tv.items():
    print(f"   {k:<22} {v:8.1f} ms")

# linear-only lower bound: what FLOPs say
P = sum(p.numel() for p in trunk.parameters())
print(f"\ntrunk params {P/1e6:.0f}M ; linear GFLOP fixed {2*P*BSZ*L_cap/1e9:.0f} vs packed {2*P*L_sum/1e9:.0f}")
json.dump({"bsz": BSZ, "seq": SEQ, "cpu_mask_ms": cpu_ms, "npatch": npatch, **{k: v for k, v in res.items()}, "trunk": tv,
           "gpu": torch.cuda.get_device_name()}, open(os.environ.get("OUT", "/dev/null"), "w"), indent=1)
