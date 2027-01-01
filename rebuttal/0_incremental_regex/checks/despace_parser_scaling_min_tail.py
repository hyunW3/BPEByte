"""Per-byte boundary cost vs prefix length on despaced text (no whitespace): official full re-apply vs min_tail.
Also natural text (DCLM) at the same lengths for contrast.
  PYTHONPATH=<lingua>:../decode python despace_parser_scaling_min_tail.py <despace.jsonl> <out.json>"""
import json, os, time, sys
from apps.aunet.data.regex_cutting import RegexPool, RegexArgs
from fast_decode import RegexMinTailBoundary, OfficialRegexBoundary
pool = RegexPool(RegexArgs(strategy={"word1": "1@1"})); pool._seg_cache = None
desp = json.loads(open(sys.argv[1]).readline())["text"].encode()
nat = ("\n".join(json.loads(l)["text"] for l in open(os.environ.get("REAL_TEXT", "/path/to/workspace/AUNet/reports/bpb_windows.jsonl")))).encode()
FEED = 64
rows = []
for name, data in (("despace", desp), ("natural", nat)):
    for L in (512, 1024, 2048, 4096, 8192):
        r = {"text": name, "prefix_bytes": L}
        for pn, cls in (("official", OfficialRegexBoundary), ("min_tail", RegexMinTailBoundary)):
            p = cls(pool); p.prime([256] + list(data[:L]))
            t = time.perf_counter()
            for b in data[L:L + FEED]:
                p.feed(b)
            r[pn] = (time.perf_counter() - t) / FEED * 1e3
        rows.append(r)
        print(f"{name:8s} prefix {L:5d} B: official {r['official']:9.3f}  min_tail {r['min_tail']:9.4f}  ms/byte", flush=True)
json.dump(rows, open(sys.argv[2], "w"), indent=1)
