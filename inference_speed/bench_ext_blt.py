"""BLT-1B (official facebookresearch/blt + released weights) latency on this host.

  prefill : 18 x 4096 B real DCLM (~72 KiB, the paper geometry), bf16, xformers (native 512-byte
            local windows in the entropy model and the local encoder/decoder), warmup 8 + 30 timed.
            Entropy model and the BLT forward are timed separately. Per-row entropies, as
            eval_suite/blt_eval/harness.py (BLT's own calculate_entropies concatenates the batch).
  decode  : batch 1, 4 KB prompt, teacher-forced on the true continuation. BLT ships no cached
            decoder, so each step re-runs entropy model + forward over the whole prefix (exactly
            BLTHarness._generate_batch). Steps/prompts are fewer than the trio bench: every step is a
            full prefix forward.

Run (bytelatent env):
  PYTHONPATH=<ext_ci>/extra_site:<ext_ci>/blt_official HF_HUB_OFFLINE=1 \
    /path/to/workspace/venvs/vllm011/bin/python apps/aunet/bench/bench_ext_blt.py
"""
import json, os, socket, statistics, sys, time

import torch

A = dict(a.split("=", 1) for a in sys.argv[1:])
W = A.get("weights", os.environ.get("BLT_WEIGHTS", "/path/to/workspace/AUNet/runs/ext_ci/blt_weights"))
TEXT = os.environ.get("REAL_TEXT", "/path/to/workspace/AUNet/reports/bpb_windows.jsonl")
THRESHOLDS = [float(t) for t in A.get("thresholds", "1.335442066192627,2.85").split(",")]
BSZ, SEQ = int(A.get("bsz", 18)), int(A.get("seq", 4096))
WARM, ITERS = int(A.get("warmup", 8)), int(A.get("iters", 30))
PB, STEPS, NP = int(A.get("prompt_bytes", 4096)), int(A.get("steps", 32)), int(A.get("n_prompts", 2))

from bytelatent.model.blt import ByteLatentTransformer
from bytelatent.transformer import LMTransformer
from bytelatent.data.patcher import PatcherArgs, entropy
from bytelatent.distributed import DistributedArgs

da = DistributedArgs(); da.configure_world()
if not torch.distributed.is_initialized():  # bytelatent otherwise always binds port 28805
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0)); port = sk.getsockname()[1]
    torch.distributed.init_process_group(backend="nccl", init_method=f"tcp://127.0.0.1:{port}",
                                         rank=0, world_size=1)
    torch.cuda.set_device(0)
model = ByteLatentTransformer.from_pretrained(f"{W}/blt_1b", local_files_only=True).to("cuda", torch.bfloat16).eval()
ent = LMTransformer.from_pretrained(f"{W}/entropy", local_files_only=True).to("cuda", torch.bfloat16).eval()
big = ("\n".join(json.loads(l)["text"] for l in open(TEXT))).encode()
a64 = lambda n: ((n + 63) // 64) * 64
a128 = lambda n: ((n + 127) // 128) * 128
BOE = 0  # BltTokenizer boe_id; byte b -> b + 4, BOS = 1


def make_patcher(th):
    p = PatcherArgs(threshold=th, realtime_patching=False, patching_device="cuda").build()
    p.entropy_model = ent
    return p


@torch.inference_mode()
def patch(patcher, toks):
    e = entropy(ent(toks)).to(torch.float32)
    pl, _ = patcher.patch(toks, include_next_token=False, entropies=e)
    P = pl.shape[1]
    if a64(P) > P:
        pl = torch.cat([pl, pl.new_zeros(pl.shape[0], a64(P) - P)], dim=1)
    return pl


def ev_time(fn):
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


out = {"model": "BLT-1B (official, xformers windows)", "gpu": torch.cuda.get_device_name(), "prefill": {}, "decode": {}}
rows = torch.tensor([[b + 4 for b in big[i * SEQ:(i + 1) * SEQ]] for i in range(BSZ)], device="cuda")
for th in (THRESHOLDS if A.get("prefill", "1") == "1" else []):
    patcher = make_patcher(th)
    try:
        with torch.inference_mode():
            pl = patch(patcher, rows)
            npatch = float((pl > 0).sum(1).float().mean())
            ent_ms = ev_time(lambda: entropy(ent(rows)))
            pat_ms = ev_time(lambda: patch(patcher, rows))
            base_ms = ev_time(lambda: model(rows, patch_lengths=pl))
            tot_ms = ev_time(lambda: model(rows, patch_lengths=patch(patcher, rows)))
            tot_iters = LAST
        d = {"bytes_per_patch": SEQ / npatch, "entropy_ms": ent_ms, "patching_ms": pat_ms,
             "model_ms": base_ms, "total_ms": tot_ms, "total_iters": tot_iters, "kib": BSZ * SEQ / 1024}
        print(f"[prefill th={th:.3f}] {SEQ/npatch:.2f} B/patch  entropy {ent_ms:.1f}  patch(total) {pat_ms:.1f}  "
              f"model {base_ms:.1f}  total {tot_ms:.1f} ms  ({tot_ms / d['kib']:.2f} ms/KiB)", flush=True)
    except Exception as e:  # the released threshold can exceed the 4096-entry global RoPE table
        d = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
        print(f"[prefill th={th:.3f}] FAILED {d['error']}", flush=True)
    out["prefill"][str(th)] = d
    torch.cuda.empty_cache()

# ---------------- decode (nocache: full prefix re-forward per byte) ----------------
stride = int(A.get("stride", PB + 2048))
for th in THRESHOLDS:
    patcher = make_patcher(th)
    walls, ent_part = [], []
    for k in range(NP + 1):
        seq = [1] + [b + 4 for b in big[k * stride:k * stride + PB + STEPS]]
        toks = torch.tensor([seq], device="cuda")
        with torch.inference_mode():
            for i in range(STEPS):
                cur_len = 1 + PB + i
                Np = a128(cur_len)
                cur = toks[:, :cur_len]
                if Np > cur_len:
                    cur = torch.cat([cur, cur.new_full((1, Np - cur_len), BOE)], dim=1)
                torch.cuda.synchronize(); t0 = time.perf_counter()
                pl = patch(patcher, cur)
                torch.cuda.synchronize(); t1 = time.perf_counter()
                nxt = int(model(cur, patch_lengths=pl)[0, cur_len - 1].argmax())
                t2 = time.perf_counter()
                if k > 0:  # prompt 0 = warmup
                    walls.append((t2 - t0) * 1e3); ent_part.append((t1 - t0) * 1e3)
    d = {"ms_per_byte": statistics.mean(walls), "patching_ms": statistics.mean(ent_part), "n_steps": len(walls), "walls": walls}
    out["decode"][str(th)] = d
    print(f"[decode  th={th:.3f}] {d['ms_per_byte']:.2f} ms/byte (patching {d['patching_ms']:.2f}) "
          f"over {len(walls)} steps, nocache", flush=True)

if os.environ.get("OUT"):
    json.dump(out, open(os.environ["OUT"], "w"), indent=1)
