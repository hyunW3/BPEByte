import os, sys, time, json, tracemalloc, gc, statistics
ROOT = os.environ.get("AUNET_ROOT", "/path/to/workspace/AUNet")
sys.path.insert(0, f"{ROOT}/lingua")
import tiktoken
from tiktoken.load import load_tiktoken_bpe
from apps.aunet.data.byte_trie import ByteTrie
sys.path.insert(0, f"{ROOT}/inference_speed")
from fast_decode import IncGreedyRoot
ranks = load_tiktoken_bpe(os.environ.get("AUNET_TOK", f"{ROOT}/tokenizer/llama3/tokenizer.model"))
toks = list(ranks.keys())
print("vocab tokens", len(toks), "total token bytes", sum(map(len, toks)), "max len", max(map(len, toks)))
gc.collect(); tracemalloc.start()
t0 = time.perf_counter()
trie = ByteTrie()
for tb in toks: trie.insert(tb)
for b in range(256): trie.insert(bytes([b]))
build_s = time.perf_counter() - t0
cur, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
# count nodes / edges
nodes = 0; edges = 0; stack = [trie.root]; maxdepth = 0; deg = []
while stack:
    n = stack.pop(); nodes += 1; edges += len(n.children); maxdepth = max(maxdepth, n.depth)
    deg.append(len(n.children)); stack.extend(n.children.values())
print(f"nodes {nodes}  edges {edges}  maxdepth {maxdepth}  internal {sum(1 for d in deg if d)}")
print(f"build {build_s:.2f}s  python heap (tracemalloc) {cur/2**20:.1f} MiB  peak {peak/2**20:.1f} MiB")
# compact CSR: per node child offset (int32) + is_token bit; per edge label uint8 + child int32
csr = nodes*4 + edges*(1+4) + nodes//8
# dense 256-way table int32 for internal nodes only
internal = sum(1 for d in deg if d)
print(f"CSR compact {csr/2**20:.2f} MiB ; dense 256xint32 for internal nodes {internal*256*4/2**20:.1f} MiB")
P = 1.3e9
for name, sz in [("python", cur), ("csr", csr)]:
    print(f"  {name}: {sz/(P*2)*100:.4f}% of 1.3B bf16 weights (2.6 GB); {sz/(P*4)*100:.4f}% of fp32")
# parse speed on real text
text = ("\n".join(json.loads(l)["text"] for l in open("/path/to/workspace/AUNet/reports/bpb_windows.jsonl"))).encode()[:9*8192]
for _ in range(2):
    p = IncGreedyRoot(trie); t = time.perf_counter(); m = [p.feed(b) for b in text]; dt = time.perf_counter() - t
print(f"IncGreedyRoot: {len(text)} B in {dt*1e3:.1f} ms = {dt/len(text)*1e6:.3f} us/byte; {dt*1e3/(len(text)/1024):.3f} ms/KiB; boundary rate {sum(m)/len(m):.3f}")
