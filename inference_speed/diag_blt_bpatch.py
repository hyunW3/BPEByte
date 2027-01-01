"""Why did the latency bench see 3.64 B/patch for BLT when BLT_execution_guide.md §5 expects ~4.08?

Same official model / patcher (xformers windows, threshold 1.335442066192627, per-row entropies) and
the same counting rule as scripts/probes/ext_ci/check_blt_window.py (patches starting on a real
byte, BOS + padding excluded). Varies one factor at a time:
  A  guide protocol: each of the 320 DCLM windows on its own row, BOS, bs 1           (expect 4.075)
  A19 same, first 19 windows only (the text the latency bench actually covered)
  B  latency-bench rows: "\n".join(windows) cut into 18 x 4096 B, no BOS, one bs-18 batch
  C  B rows one at a time (bs 1)
  D  C + BOS prepended (row = BOS + first 4095 B)
  E  windows (BOS, padded to 128) batched 18 per forward  -> isolates the batch effect
"""
import json, os, socket, sys

import torch

W = os.environ.get("BLT_WEIGHTS", "/path/to/workspace/AUNet/runs/ext_ci/blt_weights")
TEXT = os.environ.get("REAL_TEXT", "/path/to/workspace/AUNet/reports/bpb_windows.jsonl")
TH = 1.335442066192627
from bytelatent.model.blt import ByteLatentTransformer  # noqa: F401  (registers modules)
from bytelatent.transformer import LMTransformer
from bytelatent.data.patcher import PatcherArgs, entropy
from bytelatent.tokenizers.blt_tokenizer import BltTokenizer
from bytelatent.distributed import DistributedArgs

da = DistributedArgs(); da.configure_world()
if not torch.distributed.is_initialized():
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0)); port = sk.getsockname()[1]
    torch.distributed.init_process_group(backend="nccl", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
    torch.cuda.set_device(0)
ent = LMTransformer.from_pretrained(f"{W}/entropy", local_files_only=True).to("cuda", torch.bfloat16).eval()
patcher = PatcherArgs(threshold=TH, realtime_patching=False, patching_device="cuda").build()
patcher.entropy_model = ent
tok = BltTokenizer(vocab_size_unit_1=256, bpe_delim=False, add_bos=True, add_eos=False)
wins = [json.loads(l)["text"] for l in open(TEXT)]
a128 = lambda n: ((n + 127) // 128) * 128


@torch.inference_mode()
def count(rows, has_bos, bs):
    """rows: list of id lists. Returns (real bytes, patches starting on a real byte)."""
    tb = tp = 0
    for i in range(0, len(rows), bs):
        chunk = rows[i:i + bs]
        L = a128(max(len(r) for r in chunk))
        toks = torch.full((len(chunk), L), tok.boe_id, dtype=torch.long, device="cuda")
        for j, r in enumerate(chunk):
            toks[j, :len(r)] = torch.tensor(r, device="cuda")
        e = entropy(ent(toks)).to(torch.float32)
        pl, _ = patcher.patch(toks, include_next_token=False, entropies=e)
        for j, r in enumerate(chunk):
            n, lo = len(r), (1 if has_bos else 0)
            starts, pos = [], 0
            for x in pl[j].tolist():
                if x > 0:
                    starts.append(pos)
                pos += x
            tb += n - lo
            tp += sum(1 for s in starts if lo <= s < n)
    return tb, tp


res = {}
def show(k, tb, tp):
    res[k] = {"bytes": tb, "patches": tp, "bytes_per_patch": tb / tp}
    print(f"{k:<4} {tb / tp:6.3f} B/patch  ({tb} B / {tp} patches)", flush=True)

win_ids = [tok.encode(w, add_bos=True, add_eos=False) for w in wins]
show("A", *count(win_ids, True, 1))
show("A19", *count(win_ids[:19], True, 1))
big = ("\n".join(wins)).encode()
rows = [[b + 4 for b in big[i * 4096:(i + 1) * 4096]] for i in range(18)]
show("B", *count(rows, False, 18))
show("C", *count(rows, False, 1))
show("D", *count([[1] + r[:4095] for r in rows], True, 1))
show("E", *count(win_ids, True, 18))
if os.environ.get("OUT"):
    json.dump(res, open(os.environ["OUT"], "w"), indent=1)
