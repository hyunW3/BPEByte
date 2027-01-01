"""Exactness of RegexMinTailBoundary vs the official full re-application (word1, the checkpoint rule), at the
same scale as the window checks: DCLM 5 MB, DCLM bench slices, fuzz, code, long-whitespace grid + random,
hand-written adversarial counterexamples (A: long digit/punct/whitespace runs, split UTF-8 chars), a repetition grid
(B: unit x length 1-1000 x prefix/suffix), exhaustive short strings (C), invalid UTF-8 (D).
  PYTHONPATH=<lingua>:../decode python min_tail_check.py SHARD NSHARD OUT.json
Inputs (env): DCLM_VAL = DCLM validation docs (jsonl, "text"; first docs until 5 MB), REAL_TEXT = bpb_windows.jsonl,
CODE_DIR = <dir>/{py,go,c}/{py,go,c}.val.jsonl (Rosetta Code programs)."""
import itertools, json, os, random, sys, time
from apps.aunet.data.regex_cutting import RegexPool, RegexArgs
from fast_decode import OfficialRegexBoundary, RegexMinTailBoundary
k, K, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
pool = RegexPool(RegexArgs(strategy={"word1": "1@1"})); pool._seg_cache = None

def tasks():
    # DCLM val 5 MB, chunks <= 8192 B at character boundaries, each decoded from BOS
    tot = 0
    for l in open(os.environ["DCLM_VAL"]):
        cur, cb = [], 0
        for ch in json.loads(l)["text"]:
            nb = len(ch.encode())
            if cb + nb > 8192:
                yield "dclm5mb", "".join(cur).encode(), 0, b""; tot += cb; cur, cb = [], 0
            cur.append(ch); cb += nb
        if cur:
            yield "dclm5mb", "".join(cur).encode(), 0, b""; tot += cb
        if tot >= 5_000_000:
            break
    big = ("\n".join(json.loads(l)["text"] for l in open(os.environ["REAL_TEXT"]))).encode()
    for i in range(20):
        yield "dclm_bench", big[i*8192:i*8192+3839+1024], 3839, b""
    for i in range(10):
        yield "dclm_bench", big[i*8192:i*8192+3839+256], 3839, b""
    alpha = list("ab Z09 7!.,?-\n\r\t  \n") + ["é", "あ", " "]
    rng = random.Random(0)
    for _ in range(1500):
        yield "fuzz", "".join(rng.choice(alpha) for _ in range(rng.randint(60, 200))).encode(), 0, b""
    for lang in ("py", "go", "c"):
        for l in list(open(f"{os.environ['CODE_DIR']}/{lang}/{lang}.val.jsonl"))[:15]:
            s = json.loads(l)["text"].encode()[:3000]
            yield "code", s, min(256, len(s) // 2), b""
    pre = ["word", "word.", "x=1;", "12345", "!!!!", "abc\n", "end.\n", "あいう", "。"]
    ws = [" ", "\t", "\n", "\r\n", " ", "　", " \n", " \t\n "]
    post = ["", "next", "\nnext", "9", ".", " ", "\n", "あ"]
    for p, w, n, q in itertools.product(pre, ws, [64, 100, 300, 1000], post):
        yield "lws_grid", ("lead text " * 8 + p + w * (n // len(w)) + q + " tail").encode(), 0, b""
    rng = random.Random(0)
    for _ in range(300):
        parts = []
        for _ in range(rng.randint(2, 6)):
            parts.append(rng.choice(["ab", "x.", "7", "!!", "あ", "é", "q;"]))
            parts.append("".join(rng.choice(" \t\n\r 　") for _ in range(rng.randint(60, 400))))
        yield "lws_random", "".join(parts).encode(), 0, b""
    lead70 = b"lead text " * 7
    A = [b"1" * 65, b"!" * 65, b"0" + b"1" * 64, b" " + b"1" * 64, b"\n" + b" " * 100 + b"\n", b"!" + b"\n" * 100, b"  1",
         ("あ" * 22).encode(), ("\U00010400" * 17).encode(), (" " + "\U00010400" * 16 + "x").encode()]
    for d in A:
        for ld in (b"", lead70):
            yield "adversarialA", d, 0, ld
    UNITS = ["1", "!", "a", "あ", "ж", "\U00010400", "\U0001F600", "é", " ", "\t", "\r", "\n", "\r\n", " \t\r\n", " ", "!\n"]
    for u, L, p, q in itertools.product(UNITS, [1, 2, 3, 4, 15, 16, 17, 63, 64, 65, 66, 67, 127, 128, 129, 1000],
                                        ["", "x", "x ", "7", ".", ".\n"], ["", "a", "1", "!", "\n", " "]):
        yield "gridB", (p + u * L + q).encode(), 0, b""
    LEADS = [lead70, lead70 + b"word", lead70 + b"12345", lead70 + b"end.\n", b"lead text " * 6 + b" " * 12]
    for L in range(1, 7):
        for tup in itertools.product(b"a1! \n\t", repeat=L):
            for ld in LEADS:
                yield "exhaustiveC", bytes(tup), 0, ld
    D = [b"ab \x80\x80 cd", b"ab \xff\xfe cd 12", lead70 + "あ".encode()[:2], lead70 + "\U00010400".encode()[:3] + b" x 1!",
         b"ab \xc0\xaf cd", bytes(random.Random(0).randrange(256) for _ in range(400))]
    for d in D:
        yield "invalid", d, 0, b""
    rng = random.Random(0)
    for _ in range(400):
        parts = []
        for _ in range(rng.randint(20, 60)):
            parts.append(rng.choice([b"word", b"12", b"!!", b" ", b"\n", "あ".encode(), "\U00010400".encode()]) if rng.random() < 0.8
                         else bytes(rng.randrange(128, 256) for _ in range(rng.randint(1, 3))))
        yield "invalid", b"".join(parts), 0, lead70
    rng = random.Random(7)                              # short words + stray high bytes
    for _ in range(400):
        yield "invalid", b"".join(rng.choice([b"a", b"1", b"!", b" ", b"\n", bytes([rng.randrange(128, 256)])]) for _ in range(rng.randint(30, 120))), 0, lead70
    rng = random.Random(11)                             # long runs of continuation bytes right after whitespace
    for _ in range(200):
        yield "invalid", b"".join(rng.choice([b"w ", b"1 ", b"! ", b"\n"]) + bytes(rng.randrange(0x80, 0xC0) for _ in range(rng.randint(1, 90))) for _ in range(rng.randint(2, 6))), 0, lead70

res = {}; t0 = time.time()
import logging; logging.disable(logging.WARNING)            # silence the official decoder's replacement-char warnings
for i, (sec, data, prompt, lead) in enumerate(tasks()):
    if i % K != k:
        continue
    o, m = OfficialRegexBoundary(pool), RegexMinTailBoundary(pool)
    o.prime([256] + list(lead) + list(data[:prompt])); m.prime([256] + list(lead) + list(data[:prompt]))
    r = res.setdefault(sec, {"tasks": 0, "bytes": 0, "mismatch": 0, "examples": []})
    for j, b in enumerate(data[prompt:]):
        a, c = o.feed(b), m.feed(b)
        if a != c:
            r["mismatch"] += 1
            if len(r["examples"]) < 5:
                r["examples"].append({"task": i, "pos": prompt + j, "official": a, "min_tail": c,
                                      "context": (lead + data)[max(0, len(lead) + prompt + j - 30): len(lead) + prompt + j + 1].decode("utf-8", "replace")})
    r["tasks"] += 1; r["bytes"] += len(data) - prompt
    if r["tasks"] % 200 == 0:
        json.dump({"shard": k, "elapsed_s": time.time() - t0, "sections": res}, open(out, "w"), indent=1)
json.dump({"shard": k, "elapsed_s": time.time() - t0, "sections": res, "done": True}, open(out, "w"), indent=1)
print(json.dumps({s: (v["bytes"], v["mismatch"]) for s, v in res.items()}))
