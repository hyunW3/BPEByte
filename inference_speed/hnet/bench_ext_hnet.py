"""H-Net (Cartesia, released 1-stage / 2-stage XL) latency on this host.

  prefill : 9 x 8192 B real DCLM (~72 KiB, paper geometry), bf16, released kernels (Mamba2 +
            FlashAttention), warmup 8 + 30 timed (CUDA events).
  decode  : batch 1, 4 KB prompt, the released cached path (allocate_inference_cache -> forward on
            the prompt -> per-byte `step()`), teacher-forced on the true continuation, 256 steps x
            3 prompts (+1 warmup). One host read per step (the sampled byte), like the trio bench.

Run (spacebyte env, which has mamba_ssm / causal_conv1d / flash_attn):
  HNET_REPO=/path/to/workspace/hnet /path/to/home/miniconda3/envs/spacebyte/bin/python apps/aunet/bench/bench_ext_hnet.py
"""
import glob, json, os, statistics, sys, time

import torch

A = dict(a.split("=", 1) for a in sys.argv[1:])
REPO = os.environ.get("HNET_REPO", "/path/to/workspace/hnet")
sys.path.insert(0, REPO)
from hnet.models.config_hnet import AttnConfig, HNetConfig, SSMConfig
from hnet.models.mixer_seq import HNetForCausalLM

TEXT = os.environ.get("REAL_TEXT", "/path/to/workspace/AUNet/reports/bpb_windows.jsonl")
HUB = os.environ.get("HF_HUB_DIR", "/path/to/workspace/.cache/huggingface/hub")  # holds models--cartesia-ai--hnet_*
NAMES = A.get("models", "hnet_1stage_XL,hnet_2stage_XL").split(",")
BSZ, SEQ = 9, 8192
WARM, ITERS = int(A.get("warmup", 8)), int(A.get("iters", 30))
PB, STEPS, NP = int(A.get("prompt_bytes", 4096)), int(A.get("steps", 256)), int(A.get("n_prompts", 3))
big = ("\n".join(json.loads(l)["text"] for l in open(TEXT))).encode()


def load(name):
    cfg = json.load(open(f"{REPO}/configs/{name}.json"))
    cfg["ssm_cfg"], cfg["attn_cfg"] = SSMConfig(**cfg["ssm_cfg"]), AttnConfig(**cfg["attn_cfg"])
    m = HNetForCausalLM(HNetConfig(**cfg), device="cuda", dtype=torch.bfloat16)
    wp = glob.glob(f"{HUB}/models--cartesia-ai--{name}/snapshots/*/{name}.pt")[0]
    m.load_state_dict(torch.load(wp, map_location="cuda", weights_only=False))
    return m.eval()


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


out = {"gpu": torch.cuda.get_device_name()}
for name in NAMES:
    model = load(name)
    d = {}
    # ---------------- prefill ----------------
    if A.get("prefill", "1") == "1":
        rows = torch.tensor([list(big[i * SEQ:(i + 1) * SEQ]) for i in range(BSZ)], device="cuda")
        # packed=1: released varlen path (mask=None -> cu_seqlens), no padding of chunks to the batch max
        mask = None if A.get("packed", "0") == "1" else torch.ones_like(rows, dtype=torch.bool)
        d["prefill_mode"] = "packed" if mask is None else "mask"
        with torch.inference_mode():
            d["prefill_ms"] = ev_time(lambda: model(rows, mask=mask))
            d["prefill_iters"] = LAST
        d["kib"] = BSZ * SEQ / 1024
        print(f"[{name}] prefill 9x8192: {d['prefill_ms']:.1f} ms ({d['prefill_ms'] / d['kib']:.2f} ms/KiB)", flush=True)
        del rows, mask
        torch.cuda.empty_cache()
    # ---------------- decode (released cached step) ----------------
    if A.get("decode", "1") != "1":
        out[name] = d
        del model
        torch.cuda.empty_cache()
        continue
    stride = int(A.get("stride", PB + STEPS + 1024))
    walls = []
    for k in range(NP + 1):
        seq = [254] + list(big[k * stride:k * stride + PB + STEPS])  # ByteTokenizer BOS = 254
        prompt = torch.tensor([seq[:PB + 1]], device="cuda")
        cache = model.allocate_inference_cache(1, PB + 1 + STEPS + 8, dtype=torch.bfloat16)
        with torch.inference_mode():
            model(prompt, mask=torch.ones_like(prompt, dtype=torch.bool), inference_params=cache)
            for i in range(STEPS):
                tok = torch.tensor([[seq[PB + 1 + i]]], device="cuda")
                torch.cuda.synchronize(); t0 = time.perf_counter()
                o = model.step(tok, cache)
                int(o.logits[0, -1].argmax())
                if k > 0:
                    walls.append((time.perf_counter() - t0) * 1e3)
    d["decode_ms_per_byte"] = statistics.mean(walls)
    d["decode_median_ms"] = statistics.median(walls)
    d["decode_walls"] = walls
    print(f"[{name}] decode (cached step, bs1): {d['decode_ms_per_byte']:.2f} ms/byte "
          f"(median {d['decode_median_ms']:.2f}) over {len(walls)} steps", flush=True)
    out[name] = d
    del model, cache
    torch.cuda.empty_cache()

if os.environ.get("OUT"):
    json.dump(out, open(os.environ["OUT"], "w"), indent=1)
