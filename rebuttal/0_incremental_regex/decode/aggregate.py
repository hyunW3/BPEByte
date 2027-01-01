"""Aggregate <raw>/<cfg>_repN.json -> <raw>/../latency.{json,md}: mean ± t(0.975,n-1)*sd/sqrt(n) per config.
  python aggregate.py <raw dir>"""
import glob, json, math, os, re, statistics, sys
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "raw")
T = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
gpu = {}
if os.path.exists(f"{D}/gpu_map.txt"):
    for l in open(f"{D}/gpu_map.txt"):
        t, g = l.split(); gpu[t] = g.split("=")[1]
rows = {}
for f in sorted(glob.glob(f"{D}/*_rep*.json")):
    tag = os.path.basename(f)[:-5]; cfg = re.sub(r"_rep\d+$", "", tag)
    j = json.load(open(f)); (mode, m), = [(k, v) for k, v in j["modes"].items() if "ms_per_byte" in v][-1:]
    rows.setdefault(cfg, []).append(dict(ms=m["ms_per_byte"], patch=m.get("ms_patch_step"), byte=m.get("ms_byte_step"),
        bnd=m.get("boundary_rate"), parser=m.get("parser_ms_per_byte"), bps=m.get("bytes_per_step"),
        argmax=(m.get("check") or {}).get("argmax_agree"), gpu=gpu.get(tag), mode=mode))
def ci(xs):
    xs = [x for x in xs if x is not None]
    if not xs: return None, None
    mu = statistics.mean(xs); h = T.get(len(xs) - 1, 1.96) * statistics.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else float("nan")
    return mu, h
out = {}
for cfg, rs in rows.items():
    o = {"n": len(rs), "mode": rs[0]["mode"], "gpus": sorted({r["gpu"] for r in rs if r["gpu"]})}
    for k in ("ms", "patch", "byte", "parser", "bnd", "bps"):
        o[k] = ci([r[k] for r in rs])
    o["argmax"] = [r["argmax"] for r in rs if r["argmax"] is not None]
    out[cfg] = o
FAM_ORDER = ["bpebyte", "aunet-official", "aunet-window", "aunet-min_tail", "aunet-fsm", "llama"]
order = lambda c: (("free" in c), ("dk0" in c), FAM_ORDER.index(re.split(r"_(?:tf|free)_", c)[0]))
lines = ["| config | n | ms/byte | patch step ms | byte step ms | parser ms/byte | boundary rate | argmax vs full forward |", "|---|---|---|---|---|---|---|---|"]
f = lambda v, d=3: "–" if v[0] is None else (f"{v[0]:.{d}f}" + ("" if v[1] != v[1] else f" ± {v[1]:.{d}f}"))
for cfg in sorted(out, key=order):
    o = out[cfg]
    lines.append(f"| {cfg} | {o['n']} | {f(o['ms'])} | {f(o['patch'], 2)} | {f(o['byte'])} | {f(o['parser'], 4)} | {f(o['bnd'])} | {', '.join(f'{a:.3f}' for a in o['argmax'][:1]) or '–'} |")
open(f"{D}/../latency.md", "w").write("\n".join(lines) + "\n")
json.dump(out, open(f"{D}/../latency.json", "w"), indent=1)
print("\n".join(lines))
