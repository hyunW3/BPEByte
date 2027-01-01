#!/usr/bin/env python3
"""Compare a fresh std_bench LAMBADA run against the stored results, item by item.

  python3 scripts/compare_repro.py <new_root>     # <new_root>/<model>/ds0_seed1234_lambada.json
  (default <new_root> = /path/to/workspace/AUNet/reports/std_bench, run_std_bench.sh's default OUT)
"""
import json, os, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M = ["llama_1.3b", "aunet_1.3b", "bpebyte_1.3b", "blt_1b", "blt_1b_t1609", "hnet_1stage_XL"]
new_root = sys.argv[1] if len(sys.argv) > 1 else "/path/to/workspace/AUNet/reports/std_bench"
ok = True
for m in M:
    p = f"{new_root}/{m}/ds0_seed1234_lambada.json"
    if not os.path.exists(p):
        print(f"{m:16s} missing {p}"); ok = False; continue
    a = json.load(open(f"{HERE}/results/{m}/ds0_seed1234_lambada.json"))
    b = json.load(open(p))
    ta, tb = a["bits"]["lambada_openai"], b["bits"]["lambada_openai"]
    same_items = a["items"]["lambada_openai"] == b["items"]["lambada_openai"]
    flips = sum(x != y for x, y in zip(ta, tb))
    print(f"{m:16s} stored {a['score']['lambada_openai']:.2f}  new {b['score']['lambada_openai']:.2f}  "
          f"items_equal={same_items}  flipped={flips}/{len(ta)}")
    ok &= same_items and flips == 0
print("IDENTICAL" if ok else "DIFFERENT (see above)")
sys.exit(0 if ok else 1)
