"""Where the cached decoder and the cacheless reference disagree on a patch boundary, how far is the
entropy from the threshold? Entropy of the cached entropy-model step vs the full-prefix forward (as the
reference computes it), for prompts 1-2, 256 teacher-forced steps."""
import json, os, socket, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
W = os.environ.get("BLT_WEIGHTS", "/path/to/workspace/AUNet/runs/ext_ci/blt_weights")
TEXT = os.environ.get("REAL_TEXT", "/path/to/workspace/AUNet/reports/bpb_windows.jsonl")
TH, PB, STEPS, STRIDE = 1.335442066192627, 3839, 256, 8192
from bytelatent.model.blt import ByteLatentTransformer
from bytelatent.transformer import LMTransformer
from bytelatent.data.patcher import PatcherArgs, entropy
from bytelatent.distributed import DistributedArgs
from blt_cached import CachedBLT, _block_step
da = DistributedArgs(); da.configure_world()
with socket.socket() as sk:
    sk.bind(("127.0.0.1", 0)); port = sk.getsockname()[1]
torch.distributed.init_process_group(backend="nccl", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
torch.cuda.set_device(0)
model = ByteLatentTransformer.from_pretrained(f"{W}/blt_1b", local_files_only=True).to("cuda", torch.bfloat16).eval()
ent = LMTransformer.from_pretrained(f"{W}/entropy", local_files_only=True).to("cuda", torch.bfloat16).eval()
patcher = PatcherArgs(threshold=TH, realtime_patching=False, patching_device="cuda").build(); patcher.entropy_model = ent
big = ("\n".join(json.loads(l)["text"] for l in open(TEXT))).encode()
a128 = lambda n: ((n + 127) // 128) * 128
res = []
with torch.inference_mode():
    for k in (1, 2):
        seq = [1] + [b + 4 for b in big[k * STRIDE:k * STRIDE + PB + STEPS]]
        toks = torch.tensor([seq], device="cuda")
        dec = CachedBLT(model, ent, patcher, TH); dec.prefill(toks[:, :PB + 1])
        for i in range(STEPS - 1):
            p = PB + 1 + i
            h = ent.tok_embeddings(toks[:, p:p + 1])
            for li, b in enumerate(ent.layers):
                h = _block_step(b, h, p, dec.ec, li, dec.we, dec.f_ent)
            e_step = entropy(ent.output(ent.norm(h))).float()[0, 0].item()
            n = a128(p + 2); cur = torch.cat([toks[:, :p + 1], toks.new_zeros(1, n - p - 1)], 1)
            e_full = entropy(ent(cur)).float()[0, p].item()
            if (e_step > TH) != (e_full > TH):
                res.append({"prompt": k, "pos": p, "e_step": e_step, "e_full": e_full, "theta": TH,
                            "margin_full": e_full - TH, "abs_diff": abs(e_step - e_full)})
                print(res[-1], flush=True)
            dec.pos = p + 1
json.dump(res, open("boundary_margin.json", "w"), indent=1)
