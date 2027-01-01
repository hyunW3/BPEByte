#!/usr/bin/env python3
"""LZ78 / LZW dictionary control for the 100M parser ablation (companion of build_random_trie.py).

The patch vocabulary is the phrase dictionary that LZ78 or LZW builds while compressing the DCLM
training corpus (chunk.00, documents in file order, matching restarted at every document). The
dictionary grows by one phrase per parse step and is frozen once it holds `--n_vocab` entries.
Training then parses with the same online greedy byte trie as every other OnlineBPE arm; both
dictionaries are prefix-closed, so that greedy walk is exactly longest-match (LZW-style) parsing.

  LZW : starts from the 256 single bytes; step = longest match w, add w+c, next parse starts AT c.
  LZ78: starts from the empty phrase; step = longest match w (may be empty), add w+c, next parse
        starts AFTER c. The 256 single bytes are added afterwards (if missing) so the trie is total.

Written as a tiktoken-format .model (base64 token + rank per line): ranks 0..255 are the single
bytes, then phrases in insertion order. `--n_vocab` is calibrated so greedy bytes/patch on a
held-out chunk matches BPEByte root_greedy (4.566).

  python build_lz_dict.py --algo lzw --corpus <chunk.00.jsonl> --eval_corpus <chunk.14.jsonl> \
      --n_vocab 60000 --out lzw_V60000.model
"""
import argparse, base64, itertools, json


def greedy_patches(root, b):
    """Same walk as build_random_trie.greedy_patches (ByteTrie.greedy_tokenize_boundaries)."""
    cnt = pos = 0
    n = len(b)
    while pos < n:
        node, i = root, pos
        while i < n and b[i] in node:
            node = node[b[i]]
            i += 1
        pos += max(i - pos, 1)
        cnt += 1
    return cnt


def build(algo, docs, n_vocab):
    """Return (phrases in insertion order, corpus bytes consumed until the dictionary froze)."""
    root, phrases = {}, []
    if algo == "lzw":
        for x in range(256):
            root[x] = {}
            phrases.append(bytes([x]))
    used = 0
    for b in docs:
        n, pos = len(b), 0
        while pos < n:
            if len(phrases) >= n_vocab:
                return phrases, used + pos
            node, i = root, pos
            while i < n and b[i] in node:
                node = node[b[i]]
                i += 1
            if i == n:                                 # document ended inside a match
                break
            node[b[i]] = {}                            # new phrase w + c
            phrases.append(b[pos:i + 1])
            pos = i if algo == "lzw" else i + 1
        used += n
    raise SystemExit(f"corpus exhausted at {len(phrases)} phrases; pass more --sample_docs")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["lz78", "lzw"], required=True)
    ap.add_argument("--corpus", required=True, help="DCLM jsonl the dictionary is built on")
    ap.add_argument("--eval_corpus", required=True, help="jsonl to measure bytes/patch on")
    ap.add_argument("--n_vocab", type=int, nargs="+", default=[128000],
                    help="dictionary size(s) incl. the 256 single bytes; several = calibration sweep")
    ap.add_argument("--sample_docs", type=int, default=400000)
    ap.add_argument("--eval_docs", type=int, default=300)
    ap.add_argument("--out", help="write the .model (only with a single --n_vocab)")
    args = ap.parse_args()

    docs = (json.loads(l)["text"].encode() for l in itertools.islice(open(args.corpus), args.sample_docs))
    docs = list(docs)
    ev = [json.loads(l)["text"].encode() for l in itertools.islice(open(args.eval_corpus), args.eval_docs)]
    nb = sum(map(len, ev))
    for V in args.n_vocab:
        phrases, used = build(args.algo, docs, V)
        # LZ78's own single-byte phrases fold into ranks 0..255, so its token count exceeds V by
        # the number of bytes it never saw as a phrase
        tokens = [bytes([x]) for x in range(256)] + [p for p in phrases if len(p) > 1]
        assert len(set(tokens)) == len(tokens)
        root = {}
        for t in tokens:
            nd = root
            for x in t:
                nd = nd.setdefault(x, {})
        npatch = sum(greedy_patches(root, b) for b in ev)
        multi = [len(t) for t in tokens if len(t) > 1]
        print(f"{args.algo} n_vocab={V} tokens={len(tokens)} corpus_MB={used / 1e6:.1f} "
              f"mean_len={sum(multi) / len(multi):.2f} max_len={max(multi)} "
              f"greedy bytes/patch={nb / npatch:.3f}", flush=True)
        if args.out and len(args.n_vocab) == 1:
            with open(args.out, "w") as f:
                for rank, t in enumerate(tokens):
                    f.write(f"{base64.b64encode(t).decode()} {rank}\n")
            print("wrote", args.out)


if __name__ == "__main__":
    main()
