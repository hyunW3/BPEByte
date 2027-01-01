"""Batched decode throughput + correctness for BPEByte / AUNet / Transformer (batched_decode.py).

Protocol = the paper's batch-1 decode protocol (bench_fast_decode_ci.py) with B streams in lock-step:
BOS + `prompt_bytes` real DCLM bytes (slices `stride` apart), teacher-forced on each slice's own
continuation for `steps` steps (Transformer: the tokens covering the same bytes), one warm-up batch
(the first timed batch's prompts), then `n_batches` timed batches of B distinct prompts.

  python dk_run.py bench_batched.py family=bpebyte B=8 [check=1] [bucket=pow2|dense] [free=0]
  OUT=<json> to save. check=1 adds the batched-vs-batch-1 / permutation / bucket checks (small B).
Run with the main lingua checkout on PYTHONPATH (its model code matches the checkpoints).
"""
import json, os, statistics, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.environ.get("FAST_DECODE_DIR", os.path.join(HERE, "..", "..", "0_incremental_regex", "decode")))  # fast_decode.py
import torch
from omegaconf import OmegaConf

from apps.main.generate import pack_prompts
from fast_decode import (FastBPEByte, FastLlama, IncGreedyRoot, OfficialRegexBoundary, RegexMinTailBoundary,
                         RegexWindowBoundary, restore_generator_caches)
from batched_decode import BatchedHier, BatchedLlama, pw_off

A = dict(a.split("=", 1) for a in sys.argv[1:])
FAM = A.get("family", "bpebyte")
B = int(A.get("B", 1))
PB = int(A.get("prompt_bytes", 3839))
STEPS = int(A.get("steps", 256))
NB = int(A.get("n_batches", 3))
CHECK = A.get("check", "0") == "1"
BUCKET = A.get("bucket", "pow2")
FREE = A.get("free", "0") == "1"
TIMING = A.get("timing", "1") == "1"
TEXT = os.environ.get("REAL_TEXT", "/path/to/workspace/AUNet/reports/bpb_windows.jsonl")
TOK = os.environ.get("AUNET_TOK", "/path/to/workspace/AUNet/tokenizer/llama3/tokenizer.model")
ROOT = os.environ.get("AUNET_CKPT_ROOT", "/path/to/workspace/AUNet/main/main/1.3B")
CK = {"bpebyte": f"{ROOT}/bpebyte_br_greedy_root_1.3B/checkpoints/0000180000/consolidated",
      "aunet": f"{ROOT}/aunet2_1.3B/checkpoints/0000180000/consolidated",
      "llama": f"{ROOT}/llama_1.8B_paper/checkpoints/0000060000/consolidated"}[FAM]
os.environ.setdefault("TOKENIZER_PATH", TOK)
dev = "cuda"
torch.manual_seed(0)
HIER = FAM in ("bpebyte", "aunet")
AU_BOUNDARY = A.get("aunet_boundary", "official")

big = ("\n".join(json.loads(l)["text"] for l in open(TEXT))).encode()
stride = int(A.get("stride", 8192))
# slice 0 is the batch-1 bench's warm-up prompt; timed batch i uses slices 1+iB .. B+iB (at B=1 the
# timed prompts are exactly the batch-1 bench's), and the warm-up reuses the first timed batch.
n_slices = len(big) // stride - 2
NB = max(1, min(NB, n_slices // B))
assert NB * B <= n_slices, f"not enough text slices for B={B}"
cont_bytes = int(A.get("cont_bytes", 8 * STEPS if HIER else 8 * STEPS * 5))
pairs = [(big[i * stride:i * stride + PB].decode("utf-8", "ignore"),
          big[i * stride + PB:i * stride + PB + cont_bytes].decode("utf-8", "ignore")) for i in range(1, NB * B + 1)]


def load():
    if HIER:
        from apps.aunet.hierarchical import HierarchicalArgs, HierarchicalTransformer
        from apps.aunet.generate import load_consolidated_model_and_tokenizer as L
        model, tok, pool, _ = L(CK, HierarchicalTransformer, HierarchicalArgs)
        pool._seg_cache = None
        return model, tok, pool
    from apps.main.generate import load_consolidated_model_and_tokenizer as L
    model, tok, _ = L(CK)
    return model, tok, None


model, tok, pool = load()
units = [(tok.encode(p, add_bos=True, add_eos=False), tok.encode(c, add_bos=False, add_eos=False)[:STEPS])
         for p, c in pairs]
plen = min(len(p) for p, _ in units)
units = [([p[0]] + p[len(p) - plen + 1:], f) for p, f in units]  # same left-trim as the batch-1 bench
assert all(len(f) >= STEPS for _, f in units), "continuation shorter than steps"


def make_parser():
    """BPEByte: OnlineBPE trie walk. AUNet: official = released full-buffer re-apply, min_tail = the same rule
    on the shortest safe tail (the incremental rule reported in the paper), window = 64-byte bounded-tail
    heuristic, inc = O(1) incremental DFA of the same rule (aunet_incremental.py)."""
    if FAM == "bpebyte":
        return IncGreedyRoot(pool.byte_trie)
    if AU_BOUNDARY == "inc":
        from aunet_incremental import IncRegexBoundary
        return IncRegexBoundary()
    if AU_BOUNDARY == "min_tail":
        return RegexMinTailBoundary(pool)
    return OfficialRegexBoundary(pool) if AU_BOUNDARY == "official" else RegexWindowBoundary(pool)


def make_reference_parser():
    """Parser of the batch-1 reference decoder in check=1: AUNet always uses the released rule, so the
    boundary check also tests the window / incremental rule against it."""
    return OfficialRegexBoundary(pool) if FAM == "aunet" else make_parser()


TRUNK_CAP = None
if HIER and os.environ.get("BD_EAGER_PREFILL_MASK", "1") == "1":
    # The hierarchical generator builds its prefill block mask with create_block_mask(_compile=True).
    # With the 512-byte prompts of W2 that compiled kernel faults (illegal memory access) once the decode
    # graphs are captured; the eager construction gives the same mask. Prefill is not timed.
    import apps.aunet.generate as _AG
    _cbm = _AG.create_block_mask

    def _create_block_mask_eager(*a, **kw):
        kw["_compile"] = False
        return _cbm(*a, **kw)
    _AG.create_block_mask = _create_block_mask_eager
if HIER:
    _np = max(sum(1 for v in pool.get_levels_mask(list(p)) if v > 0) + 1 for p, _ in units)
    TRUNK_CAP = -(-(int(_np * 1.25) + STEPS) // 64) * 64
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
CAP = plen + STEPS + 64  # Transformer batched cache (tokens)


@torch.inference_mode()
def prefill(p):
    restore_generator_caches(model)
    packed, lengths = pack_prompts([p])
    packed, lengths = packed.cuda(), lengths.cuda()
    if HIER:
        lm = torch.tensor(pool.get_levels_mask_prefill([p], size=None, force_first=True)).unsqueeze(0).cuda()
        gen.prefill(packed.unsqueeze(0), lengths, lm)
        return int(model.vocab(model.vocab_norm(gen.decoder_cache[0]))[0, :258].argmax())
    logits = gen.prefill(packed.unsqueeze(0), lengths)
    return int(logits[0, -1].argmax())


def n_bytes(ids):
    return len(ids) if HIER else len(tok.decode(list(ids)).encode("utf-8"))


def build(bucket=BUCKET, b=B):
    prefill(units[0][0])  # the generator creates its KV caches lazily on the first prefill
    obj = (BatchedHier(gen, b, make_parser, TRUNK_CAP, bucket=bucket) if HIER
           else BatchedLlama(gen, b, CAP))
    t = time.perf_counter()
    obj.capture()
    return obj, time.perf_counter() - t


@torch.inference_mode()
def run_batch(obj, batch, collect=False, free=FREE, timed=True):
    """STEPS-1 lock-step steps over `batch` (list of (prompt, cont)). Feeds cont[k-1] at step k
    (teacher forcing) or the previous argmax (free-running), as bench_fast_decode_ci.run()."""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    firsts = obj.load([list(p) for p, _ in batch], prefill)
    torch.cuda.synchronize()
    load_ms = (time.perf_counter() - t0) * 1e3      # B batch-1 prefills + cache copies (not in walls)
    cur = firsts if free else [f[0] for _, f in batch]
    walls, ks, Ks, parse, fed, lgs, bnds = [], [], [], [], [[] for _ in batch], [], []
    st = {}
    for k in range(1, STEPS):
        torch.cuda.synchronize()
        t = time.perf_counter()
        nxt = obj.step(cur, st)
        walls.append((time.perf_counter() - t) * 1e3)
        ks.append(st["k"]); Ks.append(st["K"]); parse.append(st["parse_ms"])
        for r, c in enumerate(cur):
            fed[r].append(c)
        if HIER:
            bnds.append(list(obj.last_boundary))
        if collect:
            lgs.append(obj.logits[:, -1].float().cpu())
        cur = nxt if free else [f[k] for _, f in batch]
    return dict(walls=walls, k=ks, K=Ks, parse=parse, fed=fed, logits=lgs, bnd=bnds, load_ms=load_ms)


@torch.inference_mode()
def run_bs1(unit, fd):
    """The paper's batch-1 fast decoder (compile+tc+ring / compile), teacher-forced, logits per step."""
    with pw_off():
        return _run_bs1(unit, fd)


def _run_bs1(unit, fd):
    p, f = unit
    prefill(p)
    if HIER:
        fd.load_from_prefill(list(p))
    else:
        fd.load_from_prefill()
    fd.set_first(f[0])
    cur, lgs, bnd = f[0], [], []
    for k in range(1, STEPS):
        fd.step(cur)
        lgs.append(fd.logits[0, -1].float().cpu())
        if HIER:
            bnd.append(fd.last_boundary)
        cur = f[k]
    return torch.stack(lgs), bnd


@torch.inference_mode()
def reference_logits(p, f):
    """Full training-style forward. The attention modules' decode caches are detached for it (the
    batch-1 bench computes this before any generator cache exists)."""
    from fast_decode import _attention_modules
    saved = {}
    for a in _attention_modules(model):
        if hasattr(a, "kv_cache"):
            saved[a] = a.kv_cache
            del a.kv_cache
    try:
        return _reference_logits(p, f)
    finally:
        for a, c in saved.items():
            a.kv_cache = c


def _reference_logits(p, f):
    ids = torch.tensor([list(p) + list(f)], device=dev)
    if HIER:
        lm = torch.tensor([list(pool.get_levels_mask(list(p) + list(f)))], device=dev)
        ids, lm = ids.repeat(2, 1), lm.repeat(2, 1)
        lg = model(ids, lm, ids, lm, return_logits=True, attn_impl="fmha")
    else:
        lg = model(ids)
    return lg[0, len(p) - 1: len(p) + len(f) - 1].float().cpu()


def cmp(L, R):
    n = min(len(L), len(R))
    L, R = L[:n], R[:n]
    return {"max_abs": float((L - R).abs().max()), "argmax_agree": float((L.argmax(-1) == R.argmax(-1)).float().mean())}


res = {"family": FAM, "B": B, "bucket": BUCKET, "free_running": FREE, "gpu": torch.cuda.get_device_name(),
       "prompt_units": plen, "steps": STEPS, "n_batches": NB, "trunk_cap": TRUNK_CAP,
       "aunet_boundary": AU_BOUNDARY if FAM == "aunet" else None,
       "reference_parser": ("official" if FAM == "aunet" else None),
       "decode_kernels": os.environ.get("DK", "0") == "1"}
print(f"=== {FAM} B={B} bucket={BUCKET} {'free' if FREE else 'teacher-forced'} prompt={plen} units steps={STEPS} "
      f"batches={NB} trunk_cap={TRUNK_CAP} {torch.cuda.get_device_name()} ===", flush=True)

obj, t_cap = build()
res["capture_s"] = t_cap
print(f"captured {len(obj.graphs.graphs)} graph(s) in {t_cap:.0f}s", flush=True)
batches = [units[i * B:(i + 1) * B] for i in range(NB)]

# ---------------- correctness ----------------
if CHECK:
    chk = {}
    out = run_batch(obj, batches[0], collect=True, free=False)
    Lb = torch.stack(out["logits"])                                   # [steps-1, B, V]
    bs1 = FastBPEByte(gen, pool, mode="compile", trunk_compact=True, local_ring=True, trunk_cap=TRUNK_CAP,
                      parser_factory=make_reference_parser) if HIER else FastLlama(gen, mode="compile")
    rows = []
    for r, u in enumerate(batches[0]):
        L1, b1 = run_bs1(u, bs1)
        d = cmp(Lb[:, r], L1)
        if HIER:
            d["boundary_equal"] = [x[r] for x in out["bnd"]] == b1
        rows.append(d)
    chk["batched_vs_bs1"] = rows
    ref = reference_logits(*batches[0][0])
    chk["row0_batched_vs_full_forward"] = cmp(Lb[:, 0], ref[1:])
    chk["row0_bs1_vs_full_forward"] = cmp(run_bs1(batches[0][0], bs1)[0], ref[1:])
    if B > 1:   # stream independence: reversed row order
        outp = run_batch(obj, batches[0][::-1], collect=True, free=False)
        Lp = torch.stack(outp["logits"]).flip(1)
        chk["permutation_max_abs"] = float((Lp - Lb).abs().max())
        chk["permutation_argmax_agree"] = float((Lp.argmax(-1) == Lb.argmax(-1)).float().mean())
    if HIER and 1 < B <= 32 and BUCKET == "pow2":   # padding invariance: every trunk call at K=B
        import gc
        del obj
        gc.collect(); torch.cuda.empty_cache()
        objd, _ = build("dense")
        outd = run_batch(objd, batches[0], collect=True, free=False)
        Ld = torch.stack(outd["logits"])
        chk["bucket_dense_max_abs"] = float((Ld - Lb).abs().max())
        chk["bucket_dense_argmax_agree"] = float((Ld.argmax(-1) == Lb.argmax(-1)).float().mean())
        del objd
        gc.collect(); torch.cuda.empty_cache()
        if TIMING:
            obj, _ = build()   # rebind the pow2 caches to the attention modules
    res["check"] = chk
    agg = {k: [r[k] for r in rows] for k in rows[0]}
    print(f"[check] batched vs bs1: argmax min {min(agg['argmax_agree']):.4f} mean "
          f"{statistics.mean(agg['argmax_agree']):.4f}, max|d| {max(agg['max_abs']):.3f}"
          + (f", boundaries equal {sum(agg['boundary_equal'])}/{len(rows)}" if HIER else ""), flush=True)
    for k, v in chk.items():
        if k != "batched_vs_bs1":
            print(f"[check] {k}: {v}", flush=True)

# ---------------- timing ----------------
if TIMING:
    torch.cuda.reset_peak_memory_stats()
    run_batch(obj, batches[0])        # warm-up
    W, K_, k_, P_, emitted, per_stream, LD = [], [], [], [], 0, [], 0.0
    for bt in batches:
        o = run_batch(obj, bt)
        LD += o["load_ms"]
        W += o["walls"]; K_ += o["K"]; k_ += o["k"]; P_ += o["parse"]
        e = [n_bytes(f) for f in o["fed"]]
        emitted += sum(e)
        per_stream += [sum(o["walls"]) / x for x in e]
    tot = sum(W) / 1e3
    srt = sorted(W)
    d = {"ms_per_step": statistics.mean(W), "median_ms": statistics.median(W),
         "p99_ms": srt[min(len(srt) - 1, int(0.99 * len(srt)))],
         "agg_bytes_per_s": emitted / tot, "load_s": LD / 1e3,
         "agg_bytes_per_s_incl_prefill": emitted / (tot + LD / 1e3), "bytes_per_step_per_stream": emitted / len(W) / B,
         "ms_per_byte_per_stream": statistics.mean(per_stream),
         "parse_ms_per_step": statistics.mean(P_), "peak_mem_gib": torch.cuda.max_memory_allocated() / 2 ** 30,
         "walls": W}
    if HIER:
        d.update({"trunk_call_rate": sum(1 for x in K_ if x) / len(K_), "mean_k": statistics.mean(k_),
                  "mean_K_when_called": statistics.mean([x for x in K_ if x] or [0]),
                  "boundary_rate": statistics.mean(k_) / B, "k": k_, "K": K_,
                  "ms_trunk_step": statistics.mean([w for w, x in zip(W, K_) if x] or [0]),
                  "ms_local_step": statistics.mean([w for w, x in zip(W, K_) if not x] or [0])})
    res["timing"] = d
    print(f"{FAM} B={B}: {d['ms_per_step']:.2f} ms/step (median {d['median_ms']:.2f}, p99 {d['p99_ms']:.2f}) "
          f"{d['agg_bytes_per_s']:.0f} B/s aggregate ({d['agg_bytes_per_s_incl_prefill']:.0f} incl. prefill), {d['ms_per_byte_per_stream']:.2f} ms/byte per stream, "
          f"parse {d['parse_ms_per_step']:.3f} ms/step, peak {d['peak_mem_gib']:.1f} GiB"
          + (f" | trunk calls {d['trunk_call_rate']:.3f} of steps, mean k {d['mean_k']:.2f}, "
             f"K {d['mean_K_when_called']:.2f}, boundary rate {d['boundary_rate']:.3f}, "
             f"trunk step {d['ms_trunk_step']:.2f} / local step {d['ms_local_step']:.3f} ms" if HIER else ""), flush=True)

out = os.environ.get("OUT")
if out:
    json.dump(res, open(out, "w"), indent=1)
