"""BLT-1B optimization headroom (official code + released weights, threshold 1.335, bf16).

  pad    : global positions per row vs the padded global length (rows are padded to the batch max, x64).
  compile: prefill (18 x 4096 B) with torch.compile on every Transformer block of the entropy model, the
           global Transformer and the local encoder/decoder (dynamic=True); logits vs eager.
  floor  : GPU kernel time (profiler) of each network on ONE new position at bs1 -- what a cached decoder
           replayed as CUDA graphs would pay per step, minus attention over the cache (512-byte local
           windows, ~1k patches in the global cache). Per byte = entropy + local encoder + local decoder +
           global / (bytes per patch).
Run: CUDA_VISIBLE_DEVICES=2 PYTHONPATH=<ext_ci>/extra_site:<ext_ci>/blt_official HF_HUB_OFFLINE=1 \
     /path/to/workspace/venvs/vllm011/bin/python blt_headroom.py [OUT=...]
"""
import json, os, socket, statistics, sys

import torch

A = dict(a.split("=", 1) for a in sys.argv[1:])
W = A.get("weights", os.environ.get("BLT_WEIGHTS", "/path/to/workspace/AUNet/runs/ext_ci/blt_weights"))
TEXT = os.environ.get("REAL_TEXT", "/path/to/workspace/AUNet/reports/bpb_windows.jsonl")
TH = float(A.get("threshold", 1.335442066192627))
BSZ, SEQ, WARM, ITERS = 18, 4096, int(A.get("warmup", 8)), int(A.get("iters", 30))

from bytelatent.model.blt import ByteLatentTransformer
from bytelatent.transformer import LMTransformer
from bytelatent.data.patcher import PatcherArgs, entropy
from bytelatent.distributed import DistributedArgs

da = DistributedArgs(); da.configure_world()
if not torch.distributed.is_initialized():
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0)); port = sk.getsockname()[1]
    torch.distributed.init_process_group(backend="nccl", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
    torch.cuda.set_device(0)
model = ByteLatentTransformer.from_pretrained(f"{W}/blt_1b", local_files_only=True).to("cuda", torch.bfloat16).eval()
ent = LMTransformer.from_pretrained(f"{W}/entropy", local_files_only=True).to("cuda", torch.bfloat16).eval()
big = ("\n".join(json.loads(l)["text"] for l in open(TEXT))).encode()
a64 = lambda n: ((n + 63) // 64) * 64
patcher = PatcherArgs(threshold=TH, realtime_patching=False, patching_device="cuda").build()
patcher.entropy_model = ent
out = {"gpu": torch.cuda.get_device_name(), "threshold": TH}


@torch.inference_mode()
def patch(toks):
    e = entropy(ent(toks)).to(torch.float32)
    pl, _ = patcher.patch(toks, include_next_token=False, entropies=e)
    P = pl.shape[1]
    if a64(P) > P:
        pl = torch.cat([pl, pl.new_zeros(pl.shape[0], a64(P) - P)], dim=1)
    return pl


def ev_time(fn, warm=WARM):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(ITERS):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e))
    return statistics.mean(ts)


def gpu_ms(fn, n=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
    return sum((ev.device_time if hasattr(ev, "device_time") else ev.cuda_time) for ev in prof.events()
               if ev.device_type == torch.autograd.DeviceType.CUDA) / 1e3 / n


def wall_ms(fn, n=50):
    import time
    for _ in range(3):
        fn()
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) * 1e3 / n


rows = torch.tensor([[b + 4 for b in big[i * SEQ:(i + 1) * SEQ]] for i in range(BSZ)], device="cuda")
with torch.inference_mode():
    pl = patch(rows)
    per_row = (pl > 0).sum(1).tolist()
    out["pad"] = {"patches_per_row": per_row, "mean": statistics.mean(per_row), "padded_len": pl.shape[1],
                  "pad_waste": 1 - sum(per_row) / (len(per_row) * pl.shape[1])}
    print("pad", out["pad"], flush=True)

    # ---------------- floor of a cached decoder ----------------
    bpp = SEQ / statistics.mean(per_row)
    t1 = rows[:1, :1]
    h1 = torch.randn(1, 1, model.global_transformer.dim, device="cuda", dtype=torch.bfloat16)
    g_tok = torch.zeros(1, 1, dtype=torch.long, device="cuda")
    pl1 = torch.ones(1, 1, dtype=torch.long, device="cuda")
    f = {}
    f["entropy_model"] = (gpu_ms(lambda: ent(t1)), wall_ms(lambda: ent(t1)))
    f["global_transformer"] = (gpu_ms(lambda: model.global_transformer(embeds=h1, tokens=g_tok)),
                               wall_ms(lambda: model.global_transformer(embeds=h1, tokens=g_tok)))
    f["blt_forward_1pos"] = (gpu_ms(lambda: model(t1, patch_lengths=pl1)), wall_ms(lambda: model(t1, patch_lengths=pl1)))
    local = f["blt_forward_1pos"][0] - f["global_transformer"][0]
    floor = f["entropy_model"][0] + local + f["global_transformer"][0] / bpp
    out["floor"] = {"gpu_ms_eager_wall_ms": {k: [round(a, 3), round(b, 3)] for k, (a, b) in f.items()},
                    "local_enc_dec_and_helpers_gpu_ms": round(local, 3), "bytes_per_patch": bpp,
                    "per_byte_gpu_floor_ms": round(floor, 3)}
    print("floor", json.dumps(out["floor"]), flush=True)

# ---------------- prefill compile ----------------
full = lambda: model(rows, patch_lengths=patch(rows))
with torch.inference_mode():
    out["prefill_eager_ms"] = ev_time(full)
    ref = model(rows, patch_lengths=pl).float()
print(f"prefill eager {out['prefill_eager_ms']:.1f} ms ({out['prefill_eager_ms'] / 72:.2f} ms/KiB)", flush=True)
groups = {"entropy": list(ent.layers), "global": list(model.global_transformer.layers),
          "local_enc": list(model.local_encoder.layers), "local_dec": list(model.local_decoder.layers)}
for g, blocks in groups.items():
    for b in blocks:
        b.compile(dynamic=True)
    try:
        with torch.inference_mode():
            t = ev_time(full, warm=WARM + 4)
            o = model(rows, patch_lengths=pl).float()
            d = {"ms": t, "ms_per_kib": t / 72, "max_abs": (o - ref).abs().max().item(),
                 "argmax_agree": (o.argmax(-1) == ref.argmax(-1)).float().mean().item()}
    except Exception as ex:  # noqa
        d = {"failed": f"{type(ex).__name__}: {str(ex)[:300]}"}
    out[f"prefill_compile_upto_{g}"] = d
    print(f"prefill + compile through {g}: {d}", flush=True)
if A.get("OUT"):
    json.dump(out, open(A["OUT"], "w"), indent=1)
