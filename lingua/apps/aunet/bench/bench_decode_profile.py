"""Decode-stage CPU vs GPU bottleneck for BPEByte 1.3B vs Llama 1.8B (batch 1, KV-cached).

Per decode step: wall time (synced), GPU kernel time (torch.profiler, sum of device kernels),
number of kernel launches and host<-device syncs. Plus OnlineBPE cost: the generator's current
full-buffer recompute (get_levels_mask_gen) vs an incremental O(1)/byte greedy-root parser.
Run from lingua/: python -m apps.aunet.bench.bench_decode_profile family=bpebyte|llama
"""
import json, os, sys, time, statistics
from collections import defaultdict
import torch
from omegaconf import OmegaConf
from torch.profiler import profile, ProfilerActivity
from apps.main.generate import pack_prompts, sample_tokens
from apps.aunet.data.data import DataArgs
from lingua.tokenizer import build_tokenizer

A = dict(a.split("=") for a in sys.argv[1:])
FAM = A.get("family", "bpebyte"); PB = int(A.get("prompt_bytes", 4096)); STEPS = int(A.get("steps", 200))
TEXT = os.environ.get("REAL_TEXT", "/path/to/workspace/AUNet/reports/bpb_windows.jsonl")
TOK = os.environ.get("AUNET_TOK", "/path/to/workspace/AUNet/tokenizer/llama3/tokenizer.model")
big = ("\n".join(json.loads(l)["text"] for l in open(TEXT))).encode()
p_str = big[:PB].decode("utf-8", "ignore"); c_str = big[PB:PB + 8 * STEPS].decode("utf-8", "ignore")
torch.manual_seed(0)

if FAM == "bpebyte":
    from apps.aunet.hierarchical import HierarchicalArgs, HierarchicalTransformer
    from apps.aunet.generate import (PackedHierarchicalCausalTransformerGenerator as Gen,
                                     PackedHierarchicalCausalTransformerGeneratorArgs as GenArgs)
    from apps.aunet.data.regex_cutting import RegexPool
    fc = OmegaConf.load("apps/aunet/configs/bpebyte_root_greedy_1.3B_b200.yaml")
    ma = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(HierarchicalArgs()), fc.model))
    da = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(DataArgs()), fc.data))
    ma.vocab_size = 258; ma.patch_read_delay = 0; ma.max_seqlens[0] = PB + 2 * STEPS + 128
    da.regex.bpe_tokenizer_path = TOK
    tok = build_tokenizer("bytes", None)
    pool = RegexPool(da.regex); pool._seg_cache = None
    model = HierarchicalTransformer(ma).cuda().bfloat16(); model.init_weights(); model.eval()
    gc = GenArgs(temperature=0.0, max_gen_len=STEPS, max_tokens=PB + 2 * STEPS + 128, dtype="bf16")
    gc.regex_buffer_size = None; gc.use_regex_for_level_mask = False
    gen = Gen(gc, model, tok, pool)
    p = tok.encode(p_str, add_bos=True, add_eos=False); f = tok.encode(c_str, add_bos=False, add_eos=False)[:STEPS]
    settled = list(pool.get_levels_mask(list(p) + list(f)))
else:
    from apps.main.transformer import LMTransformer, LMTransformerArgs
    from apps.main.generate import PackedCausalTransformerGenerator as Gen, PackedCausalTransformerGeneratorArgs as GenArgs
    fc = OmegaConf.load("apps/main/configs/llama_1.8B_b200.yaml")
    ma = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(LMTransformerArgs()), fc.model))
    ma.vocab_size = 128256
    tok = build_tokenizer("tiktoken", TOK)
    p = tok.encode(p_str, add_bos=True, add_eos=False); f = tok.encode(c_str, add_bos=False, add_eos=False)[:STEPS]
    ma.max_seqlen = len(p) + STEPS + 128
    model = LMTransformer(ma).cuda().bfloat16(); model.init_weights(); model.eval()
    gen = Gen(GenArgs(temperature=0.0, max_gen_len=STEPS, max_tokens=ma.max_seqlen, dtype="bf16"), model, tok)

@torch.inference_mode()
def prefill():
    packed, lengths = pack_prompts([p]); packed, lengths = packed.cuda(), lengths.cuda()
    if FAM == "bpebyte":
        lm = torch.tensor(pool.get_levels_mask_prefill([p], size=None, force_first=True)).unsqueeze(0).cuda()
        gen.prefill(packed.unsqueeze(0), lengths, lm)
    else:
        gen.prefill(packed.unsqueeze(0), lengths)
    torch.cuda.synchronize()

@torch.inference_mode()
def step(i):
    """one decode step; returns (mask_ms, is_boundary)."""
    cur = torch.tensor([[f[i - 1]]], device="cuda")
    if FAM == "bpebyte":
        t = time.perf_counter(); gen.get_level_mask(cur, None); mms = (time.perf_counter() - t) * 1e3
        b = settled[len(p) + i - 1]
        lm = torch.tensor([[b]], device="cuda")
        logits, _ = gen.generate_next_token(cur, lm)
    else:
        mms, b = 0.0, 1
        logits = gen.generate_next_token(cur)
    sample_tokens(logits, 0.0)
    return mms, b > 0

N = min(STEPS, len(f))
# ---- wall-clock pass ----
for _ in range(2):  # warmup (compiles flex kernels etc.)
    prefill(); [step(i) for i in range(2, 30)]
prefill()
wall = defaultdict(list); mask = []
for i in range(2, N):
    torch.cuda.synchronize(); t = time.perf_counter()
    mms, isb = step(i); torch.cuda.synchronize()
    wall[isb].append((time.perf_counter() - t) * 1e3 - mms); mask.append(mms)

# ---- profiler pass: GPU kernel time per step, launches, syncs ----
prefill()
NP = 60
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    flags = []
    for i in range(2, 2 + NP):
        with torch.profiler.record_function(f"STEP{i}"):
            _, isb = step(i)
        flags.append(isb)
    torch.cuda.synchronize()
evs = prof.events()
CPU, CUDA = torch.autograd.DeviceType.CPU, torch.autograd.DeviceType.CUDA
steps = sorted([e for e in evs if e.name.startswith("STEP") and e.device_type == CPU], key=lambda e: e.time_range.start)
kern = sorted([(e.time_range.start, e.time_range.end) for e in evs if e.device_type == CUDA and not e.name.startswith("STEP")])
cpu_rt = [e for e in evs if e.device_type == CPU]
LAUNCH = ("cudaLaunchKernel", "cuLaunchKernel", "cudaLaunchKernelExC", "cuLaunchKernelEx")
SYNC = ("cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaEventSynchronize")
def union(iv, lo, hi):
    tot, cur_s, cur_e = 0, None, None
    for a, b in iv:
        a, b = max(a, lo), min(b, hi)
        if b <= a: continue
        if cur_e is None or a > cur_e:
            if cur_e is not None: tot += cur_e - cur_s
            cur_s, cur_e = a, b
        else: cur_e = max(cur_e, b)
    if cur_e is not None: tot += cur_e - cur_s
    return tot
stats = defaultdict(lambda: defaultdict(list))
for k, (s_, isb) in enumerate(zip(steps, flags)):
    st = s_.time_range.start
    en = steps[k + 1].time_range.start if k + 1 < len(steps) else s_.time_range.end + 2000
    cpu_en = s_.time_range.end
    inwin = [e for e in cpu_rt if st <= e.time_range.start <= cpu_en]
    stats[isb]["gpu_us"].append(union(kern, st, en))
    stats[isb]["launch"].append(sum(e.name in LAUNCH for e in inwin))
    stats[isb]["sync"].append(sum(e.name in SYNC for e in inwin))
    stats[isb]["memcpy"].append(sum(e.name == "cudaMemcpyAsync" for e in inwin))
out = {"family": FAM, "gpu": torch.cuda.get_device_name(), "prompt_units": len(p)}
print(f"\n=== {FAM}  prompt {len(p)} units, {torch.cuda.get_device_name()} ===")
for isb in (True, False):
    if not wall[isb]:
        continue
    w = statistics.median(wall[isb]); g = statistics.median(stats[isb]["gpu_us"]) / 1e3 if stats[isb]["gpu_us"] else float("nan")
    L = statistics.median(stats[isb]["launch"]) if stats[isb]["launch"] else 0; S = statistics.median(stats[isb]["sync"]); M = statistics.median(stats[isb]["memcpy"])
    tag = ("trunk(boundary) step" if isb else "byte-only step") if FAM == "bpebyte" else "token step"
    print(f"{tag:<22} n={len(wall[isb]):4d}  wall {w:6.2f} ms | GPU kernels {g:6.2f} ms ({100*g/w:4.1f}% busy) | launches {L:.0f} | stream-syncs {S:.0f} memcpy {M:.0f}")
    out[tag] = {"n": len(wall[isb]), "wall_ms": w, "gpu_ms": g, "launches": L, "syncs": S, "memcpy": M}
if FAM == "bpebyte":
    nb = len(wall[True]); nn = len(wall[False])
    avg = (sum(wall[True]) + sum(wall[False])) / (nb + nn)
    out["mean_step_ms"] = avg; out["mask_ms_median"] = statistics.median(mask); out["boundary_rate"] = nb / (nb + nn)
    print(f"mean model ms/byte {avg:.2f} (boundary rate {nb/(nb+nn):.3f}) ; OnlineBPE gen-mask (full-buffer recompute) median {statistics.median(mask):.2f} ms/step")

    # ---- OnlineBPE: full recompute vs incremental greedy-root ----
    trie = pool.byte_trie
    def full(buf):
        t = time.perf_counter(); pool.get_levels_mask(buf); return (time.perf_counter() - t) * 1e3
    for n in (1024, 4096, 8192):
        buf = list(big[:n]); full(buf)
        out[f"full_recompute_ms_{n}"] = statistics.median(full(buf) for _ in range(5))
        print(f"  full-buffer recompute at buffer {n:5d} B: {out[f'full_recompute_ms_{n}']:.2f} ms/step")

    class IncGreedyRoot:
        """greedy (no backtracking) + root placement: byte t is a boundary iff it cannot extend
        the current trie path. Decided the moment byte t arrives -> O(1)/byte, no lookahead."""
        def __init__(s, root): s.root = root; s.node = None
        def feed(s, b):
            if s.node is not None and b in s.node.children:
                s.node = s.node.children[b]; return 0
            s.node = s.root.children.get(b)  # None for bytes outside the trie -> 1-byte patch
            return 1
    data = list(big[:65536])
    ref = pool.get_levels_mask(data)
    inc = IncGreedyRoot(trie.root); got = [inc.feed(b) for b in data]
    mism = sum(1 for a, b in zip(ref[1:-1], got[1:-1]) if (a > 0) != (b > 0))
    t = time.perf_counter(); inc = IncGreedyRoot(trie.root); [inc.feed(b) for b in data]; dt = (time.perf_counter() - t)
    out["incremental_us_per_byte"] = dt / len(data) * 1e6; out["incremental_mismatch"] = mism
    print(f"  incremental greedy-root parser: {dt/len(data)*1e6:.3f} us/byte (pure Python); mismatches vs batch mask: {mism}/{len(data)-2}")
json.dump(out, open(os.environ.get("OUT", "/dev/null"), "w"), indent=1)
