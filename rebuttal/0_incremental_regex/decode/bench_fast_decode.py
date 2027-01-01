"""Batch-1 decode latency: eager generator vs static/sync-free step (eager, CUDA graph, torch.compile
+ CUDA graph), BPEByte 1.3B and Llama 1.8B, random-init or trained checkpoint.

  random : teacher-forced on real DCLM continuation (realistic boundaries without a trained model)
  ckpt   : free-running greedy generation from the checkpoint (real generated text) + a teacher-forced
           correctness pass against the full training forward (logits diff / argmax agreement)

Run with the main checkout on PYTHONPATH (its model code matches the checkpoints):
  PYTHONPATH=<lingua> python apps/aunet/bench/bench_fast_decode.py family=bpebyte weights=ckpt
"""
import json, os, statistics, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from omegaconf import OmegaConf

from apps.main.generate import pack_prompts
from fast_decode import (FastBPEByte, FastLlama, IncGreedyRoot, OfficialRegexBoundary, RegexWindowBoundary, RegexFSMBoundary, RegexMinTailBoundary,
                         restore_generator_caches)

A = dict(a.split("=", 1) for a in sys.argv[1:])
FAM = A.get("family", "bpebyte")
WEIGHTS = A.get("weights", "random")
PB = int(A.get("prompt_bytes", 4096))
STEPS = int(A.get("steps", 256))
NP = int(A.get("n_prompts", 3))
MODES = A.get("modes", "orig,eager,graph,compile").split(",")
TEXT = os.environ.get("REAL_TEXT", "/path/to/workspace/AUNet/reports/bpb_windows.jsonl")
TOK = os.environ.get("AUNET_TOK", "/path/to/workspace/AUNet/tokenizer/llama3/tokenizer.model")
ROOT = os.environ.get("AUNET_CKPT_ROOT", "/path/to/workspace/AUNet/main/main/1.3B")
CK = {"bpebyte": f"{ROOT}/bpebyte_br_greedy_root_1.3B/checkpoints/0000180000/consolidated",
      "aunet": f"{ROOT}/aunet2_1.3B/checkpoints/0000180000/consolidated",
      "llama": f"{ROOT}/llama_1.8B_paper/checkpoints/0000060000/consolidated"}[FAM]
os.environ.setdefault("TOKENIZER_PATH", TOK)
FREE = WEIGHTS == "ckpt" and A.get("free", "1") == "1"
dev = "cuda"
torch.manual_seed(0)
# hierarchical byte models share one decode path; they differ only in how a byte's boundary is decided
HIER = FAM in ("bpebyte", "aunet")


AU_BOUNDARY = A.get("aunet_boundary", "official")  # official: released full-buffer regex | window: bounded tail | fsm: O(1) state machine


def make_parser():
    """OnlineBPE greedy-root trie walk (BPEByte) / AU-Net regex: the released full-buffer rule by
    default, or our bounded-tail variant with aunet_boundary=window."""
    if FAM == "bpebyte":
        return IncGreedyRoot(pool.byte_trie)
    return {"official": OfficialRegexBoundary, "window": RegexWindowBoundary, "fsm": RegexFSMBoundary,
            "min_tail": RegexMinTailBoundary}[AU_BOUNDARY](pool)

big = ("\n".join(json.loads(l)["text"] for l in open(TEXT))).encode()
# stride=8192 + prompt_bytes=3839 is the shared cross-model protocol (bench_ext_*.py use the same
# slices): BOS + 3839 B prompt + 256 decoded bytes = 4096 B, BLT's context length.
stride = int(A.get("stride", PB + 8 * STEPS + 1024))
pairs = [(big[i * stride:i * stride + PB].decode("utf-8", "ignore"),
          big[i * stride + PB:i * stride + PB + 8 * STEPS].decode("utf-8", "ignore")) for i in range(NP + 1)]


def load():
    if HIER:
        from apps.aunet.hierarchical import HierarchicalArgs, HierarchicalTransformer
        from apps.aunet.generate import load_consolidated_model_and_tokenizer as L
        from apps.aunet.data.regex_cutting import RegexPool, RegexArgs
        from lingua.args import dataclass_from_dict
        from lingua.tokenizer import build_tokenizer
        if WEIGHTS == "ckpt":
            model, tok, pool, _ = L(CK, HierarchicalTransformer, HierarchicalArgs)
        else:
            cfg = OmegaConf.load(os.path.join(CK, "params.json"))
            model = HierarchicalTransformer(dataclass_from_dict(HierarchicalArgs, cfg.model, strict=False))
            model.init_weights()
            model = model.cuda().bfloat16().eval()
            ra = dataclass_from_dict(RegexArgs, cfg.data.regex, strict=False)
            ra.bpe_tokenizer_path = TOK
            pool = RegexPool(ra)
            tok = build_tokenizer("bytes", None)
        pool._seg_cache = None
        return model, tok, pool
    from apps.main.transformer import LMTransformer, LMTransformerArgs
    from apps.main.generate import load_consolidated_model_and_tokenizer as L
    from lingua.args import dataclass_from_dict
    from lingua.tokenizer import build_tokenizer
    if WEIGHTS == "ckpt":
        model, tok, _ = L(CK)
    else:
        cfg = OmegaConf.load(os.path.join(CK, "params.json"))
        model = LMTransformer(dataclass_from_dict(LMTransformerArgs, cfg.model, strict=False))
        model.init_weights()
        model = model.cuda().bfloat16().eval()
        tok = build_tokenizer("tiktoken", TOK)
    return model, tok, None


# prefill_mask_eager=1: build the generator's PREFILL block mask without torch.compile when the dense mask
# is small. On despaced prompts the AU-Net trunk prefill has few patches (e.g. 241), and the compiled
# create_block_mask kernel hits "illegal memory access" while autotuning. Prefill is not part of the
# decode timing, and the resulting BlockMask is identical; the decode path is unchanged.
if A.get("prefill_mask_eager", "0") == "1":
    import apps.aunet.generate as _ag, apps.main.generate as _mg
    for _m in (_ag, _mg):
        if hasattr(_m, "create_block_mask"):
            _orig_cbm = _m.create_block_mask
            def _cbm(mask_mod, B, H, Q, KV, *a, _orig=_orig_cbm, **k):
                if int(Q) * int(KV) <= (1 << 26):
                    k["_compile"] = False
                return _orig(mask_mod, B, H, Q, KV, *a, **k)
            _m.create_block_mask = _cbm
    print("[prefill_mask_eager] prefill block masks built without torch.compile when Q*KV <= 2^26", flush=True)

model, tok, pool = load()
units = [(tok.encode(p, add_bos=True, add_eos=False), tok.encode(c, add_bos=False, add_eos=False)[:STEPS])
         for p, c in pairs]
plen = min(len(p) for p, _ in units)
units = [([p[0]] + p[len(p) - plen + 1:], f) for p, f in units]  # trim from the left: the prompt still abuts its continuation
# compact trunk cache: room for the longest prompt's patches (+25%) and one patch per generated byte
TRUNK_CAP = None
if HIER:
    _np = max(sum(1 for v in pool.get_levels_mask(list(p)) if v > 0) + 1 for p, _ in units)
    TRUNK_CAP = -(-(int(_np * 1.25) + STEPS) // 64) * 64
    print(f"prompt patches <= {_np}; compact trunk cache = {TRUNK_CAP} slots (bytes cache = {plen + 2 * STEPS + 128})")


@torch.inference_mode()
def reference_logits(p, f):
    """Full training-style forward over prompt+continuation (sliding windows honoured: fmha)."""
    ids = torch.tensor([list(p) + list(f)], device=dev)
    if HIER:
        lm = torch.tensor([list(pool.get_levels_mask(list(p) + list(f)))], device=dev)
        ids, lm = ids.repeat(2, 1), lm.repeat(2, 1)  # MaxSumMask.squeeze() needs bsz >= 2
        lg = model(ids, lm, ids, lm, return_logits=True, attn_impl="fmha")
    else:
        lg = model(ids)
    return lg[0, len(p) - 1: len(p) + len(f) - 1].float().cpu()  # row k predicts f[k]


refs = reference_logits(*units[0]) if WEIGHTS == "ckpt" else None

# ---------------- generator ----------------
if HIER:
    from apps.aunet.generate import (PackedHierarchicalCausalTransformerGenerator as Gen,
                                     PackedHierarchicalCausalTransformerGeneratorArgs as GA)
    gc = GA(temperature=0.0, max_gen_len=STEPS, max_tokens=plen + 2 * STEPS + 128, dtype="bf16")
    gc.regex_buffer_size = None
    gc.use_regex_for_level_mask = False
    gen = Gen(gc, model, tok, pool)
else:
    from apps.main.generate import (PackedCausalTransformerGenerator as Gen,
                                    PackedCausalTransformerGeneratorArgs as GA)
    gen = Gen(GA(temperature=0.0, max_gen_len=STEPS, max_tokens=plen + STEPS + 128, dtype="bf16"), model, tok)


@torch.inference_mode()
def prefill(p):
    restore_generator_caches(model)  # a fast decoder may have swapped in its own compact/ring caches
    packed, lengths = pack_prompts([p])
    packed, lengths = packed.cuda(), lengths.cuda()
    if HIER:
        lm = torch.tensor(pool.get_levels_mask_prefill([p], size=None, force_first=True)).unsqueeze(0).cuda()
        gen.prefill(packed.unsqueeze(0), lengths, lm)
        # first byte from the output head on the generator's prefill state
        return int(model.vocab(model.vocab_norm(gen.decoder_cache[0]))[0, :258].argmax())
    logits = gen.prefill(packed.unsqueeze(0), lengths)
    return int(logits[0, -1].argmax())


fast_objs = {}


@torch.inference_mode()
def run(mode, unit, collect=False, free=FREE):
    """Decode STEPS-1 steps. Returns per-step wall ms, boundary flags, emitted units, logits."""
    p, f = unit
    first = prefill(p)
    first = first if free else f[0]
    walls, bnd, outs, lgs = [], [], [first], []
    if mode == "orig":
        # routing only: the generator's own get_level_mask below already pays the released
        # (full-buffer) boundary cost, so route with a cheap parser of identical boundaries
        parser = (IncGreedyRoot(pool.byte_trie) if FAM == "bpebyte" else RegexWindowBoundary(pool)) if HIER else None
        if parser:
            parser.prime(p)
        cur, nxt = first, None
        for k in range(1, STEPS):
            torch.cuda.synchronize()
            t = time.perf_counter()
            ct = torch.tensor([[cur]], device=dev)
            if HIER:
                gen.get_level_mask(ct, None)              # the generator's own (full-recompute) cost
                b = parser.feed(cur)
                lg, _ = gen.generate_next_token(ct, torch.tensor([[b]], device=dev))
                lg_n = model.vocab(model.vocab_norm(gen.decoder_cache[0]))[None, :, :258]
                nxt = int(lg_n[0, -1].argmax())
                bnd.append(b)
                if collect:
                    lgs.append((lg[0, -1, :258].float().cpu(), lg_n[0, -1].float().cpu()))
            else:
                lg = gen.generate_next_token(ct)
                nxt = int(lg[0, -1].argmax())
                if collect:
                    lgs.append(lg[0, -1].float().cpu())
            walls.append((time.perf_counter() - t) * 1e3)
            outs.append(nxt)
            cur = nxt if free else f[k]
        return walls, bnd, outs, lgs
    fd = fast_objs.get(mode)
    if fd is None:
        base, *flags = mode.split("+")   # e.g. compile+tc+ring
        fd = (FastBPEByte(gen, pool, mode=base, trunk_compact="tc" in flags,
                          local_ring="ring" in flags, trunk_cap=TRUNK_CAP, parser_factory=make_parser)
              if HIER else FastLlama(gen, mode=base))
        fast_objs[mode] = fd
    if HIER:
        fd.load_from_prefill(list(p))
    else:
        fd.load_from_prefill()
    fd.set_first(first)
    cur = first
    for k in range(1, STEPS):
        torch.cuda.synchronize()
        t = time.perf_counter()
        nxt = fd.step(None if free else cur) if HIER else fd.step(None if free else cur)
        walls.append((time.perf_counter() - t) * 1e3)
        if HIER:
            bnd.append(fd.last_boundary)
        if collect:
            lgs.append(fd.logits[0, -1].float().cpu())
        outs.append(nxt)
        cur = nxt if free else f[k]
    return walls, bnd, outs, lgs


def n_bytes(ids):
    if HIER:
        return len(ids)
    return len(tok.decode(ids).encode("utf-8"))


result = {"family": FAM, "weights": WEIGHTS, "free_running": FREE, "gpu": torch.cuda.get_device_name(),
          "prompt_units": plen, "steps": STEPS, "modes": {}}
print(f"=== {FAM} weights={WEIGHTS} {'free-running' if FREE else 'teacher-forced'} prompt={plen} units, "
      f"{STEPS} steps, {torch.cuda.get_device_name()} ===")

# ---- correctness (ckpt only): teacher-forced logits vs full forward ----
if refs is not None:
    for mode in MODES:
        _, _, _, lgs = run(mode, units[0], collect=True, free=False)
        r = refs[1:len(lgs) + 1]
        def cmp(L):
            L = torch.stack(L)
            return {"max_abs": float((L - r).abs().max()), "argmax_agree": float((L.argmax(-1) == r.argmax(-1)).float().mean())}
        if mode == "orig" and HIER:
            result["modes"].setdefault(mode, {})["check_raw_head"] = cmp([a for a, _ in lgs])
            result["modes"][mode]["check"] = cmp([b for _, b in lgs])
            print(f"[check] orig generator head: {result['modes'][mode]['check_raw_head']}")
        else:
            result["modes"].setdefault(mode, {})["check"] = cmp(lgs)
        print(f"[check] {mode:<8} vs full forward: {result['modes'][mode]['check']}")

# ---- timing ----
for mode in MODES:
    run(mode, units[0])  # warmup / compile / graph capture
    allw, allb, emitted, parser_s = [], [], 0, 0.0
    for u in units[1:]:
        w, b, outs, _ = run(mode, u)
        parser_s += getattr(fast_objs.get(mode), "parser_s", 0.0)
        allw += w
        allb += b
        # bytes advanced per step = the units FED: the sample when free-running, the forced text otherwise
        emitted += n_bytes(outs[:len(w)] if FREE else list(u[1][:len(w)]))
    ms_step = statistics.mean(allw)
    d = result["modes"].setdefault(mode, {})
    d.update({"ms_per_step": ms_step, "median_ms": statistics.median(allw),
              "bytes_per_step": emitted / len(allw), "ms_per_byte": sum(allw) / emitted, "walls": allw, "emitted": emitted,
              "parser_ms_per_byte": parser_s * 1e3 / emitted})
    line = f"{mode:<8} {ms_step:7.2f} ms/step (median {statistics.median(allw):6.2f})  {d['ms_per_byte']:6.2f} ms/byte"
    if HIER:
        wb = [w for w, x in zip(allw, allb) if x]
        wn = [w for w, x in zip(allw, allb) if not x]
        d.update({"boundary_rate": len(wb) / len(allw), "ms_patch_step": statistics.mean(wb),
                  "ms_byte_step": statistics.mean(wn)})
        line += f" | patch-step {d['ms_patch_step']:6.2f}  byte-step {d['ms_byte_step']:6.2f}  boundary rate {d['boundary_rate']:.3f}"
    else:
        line += f" | {d['bytes_per_step']:.2f} bytes/token"
    print(line, flush=True)

# ---- host-sync count per decode step (sync_profile=1): teacher-forced vs free-running ----
# (a) torch.cuda.set_sync_debug_mode("warn") switched on only inside fd.step(): every synchronizing CUDA
#     call made by the step (e.g. .item(), D2H copy, stream/device sync) raises one warning;
# (b) torch.profiler: CUDA runtime calls (memcpy / synchronize / graph launch) whose start lies inside a
#     "decode_step" record_function range. The bench's own torch.cuda.synchronize() before each step is
#     outside the step and is not counted.
if A.get("sync_profile", "0") == "1":
    import collections, warnings
    from torch.profiler import profile, ProfilerActivity, record_function
    sp = {}
    for mode in MODES:
        if mode == "orig":
            continue
        for fr in (False, True):
            run(mode, units[1], free=fr)                        # warm (compile / graph capture done)
            fd = fast_objs[mode]
            cls = type(fd); orig_step = cls.step
            nwarn = [0]; nsteps = [0]
            def counted(self, *a, **k):
                with warnings.catch_warnings(record=True) as ws:
                    warnings.simplefilter("always")
                    torch.cuda.set_sync_debug_mode("warn")
                    try:
                        with record_function("decode_step"):
                            r = orig_step(self, *a, **k)
                    finally:
                        torch.cuda.set_sync_debug_mode("default")
                nwarn[0] += sum("synchroniz" in str(w.message) for w in ws); nsteps[0] += 1
                return r
            cls.step = counted
            try:
                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                    run(mode, units[1], free=fr)
            finally:
                cls.step = orig_step
            evs = prof.events()
            rngs = sorted((e.time_range.start, e.time_range.end) for e in evs if e.name == "decode_step")
            import bisect
            starts = [s for s, _ in rngs]
            def inside(t):
                i = bisect.bisect_right(starts, t) - 1
                return i >= 0 and t <= rngs[i][1]
            cnt = collections.Counter(e.name for e in evs
                                      if e.name.startswith("cuda") and inside(e.time_range.start)
                                      and any(k in e.name for k in ("Synchronize", "Memcpy", "GraphLaunch", "LaunchKernel")))
            item = sum(1 for e in evs if e.name == "aten::_local_scalar_dense" and inside(e.time_range.start))
            n = max(len(rngs), 1)
            key = f"{mode}/{'free' if fr else 'teacher_forced'}"
            sp[key] = {"steps": nsteps[0], "sync_warnings_per_step": nwarn[0] / max(nsteps[0], 1),
                       "item_per_step": item / n, "runtime_calls_per_step": {k: v / n for k, v in sorted(cnt.items())}}
            print(f"[sync] {key}: {sp[key]}", flush=True)
    result["sync_profile"] = sp

out = os.environ.get("OUT")
if out:
    json.dump(result, open(out, "w"), indent=1)
