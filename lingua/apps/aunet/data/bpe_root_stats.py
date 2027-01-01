"""Gather, from the training corpus, the causal statistic that lets before_root boundary
placement be decided WITHOUT the 1-byte lookahead.

During bt (longest-match) tokenization the walk passes through several `is_token` trie nodes at
increasing depth and commits the DEEPEST one (the longest match), which it only learns is longest
by hitting the dead-end one byte past it -> the leak. Here we record, per `is_token` node (keyed by
its token bytes), how often it was the COMMITTED match ("go to root") vs merely passed through
(a longer match won). At inference, `P(commit | node) = commit / visit` lets us decide commit-or-
continue causally at each `is_token` node, no next-byte lookahead.

Usage:
  python -m apps.aunet.data.bpe_root_stats --tokenizer tokenizer/llama3/tokenizer.model \
      --data data/dclm_baseline_1.0_2shards_shuffled --max-bytes 30000000 --out runs/root_stats.json
"""
import argparse, glob, json, os, sys, time


def gather(trie, byte_array, commit, visit, ccommit=None, cvisit=None):
    """Run the exact bt walk; tally per-is_token-node commit/visit. byte_array: bytes/bytearray.
    If ccommit/cvisit given, ALSO tally context-conditioned counts keyed by (prev_byte || token):
    prev_byte = the byte just before the current token start (causally known at inference). Lets the
    boundary decision depend on the preceding char (word-start vs mid-word) -> less over-segmentation."""
    pos, n = 0, len(byte_array)
    root = trie.root
    while pos < n:
        node = root
        longest_match = 1
        passed = []                      # token-bytes of every is_token node walked, by depth
        path = bytearray()
        i = pos
        broke = False
        while i < n:
            b = byte_array[i]
            child = node.children.get(b)
            if child is None:
                broke = True
                break
            node = child
            path.append(b)
            if node.is_token:
                longest_match = i - pos + 1
                passed.append(bytes(path))
            i += 1
        if not broke and node.is_token:   # ran to end of array on a valid token
            longest_match = n - pos
        prev = bytes([byte_array[pos - 1]]) if pos > 0 else None  # context = previous byte
        for tb in passed:
            visit[tb] = visit.get(tb, 0) + 1
            is_commit = len(tb) == longest_match  # this is_token node IS the committed (longest) match
            if is_commit:
                commit[tb] = commit.get(tb, 0) + 1
            if cvisit is not None and prev is not None:
                ck = prev + tb
                cvisit[ck] = cvisit.get(ck, 0) + 1
                if is_commit:
                    ccommit[ck] = ccommit.get(ck, 0) + 1
        pos += longest_match


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--data", required=True, help="dir of *.jsonl or a single file")
    ap.add_argument("--max-bytes", type=int, default=30_000_000)
    ap.add_argument("--text-key", default="text")
    ap.add_argument("--min-ctx-count", type=int, default=20, help="min visits to keep a context entry")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sys.path.insert(0, os.getcwd())
    from lingua.tokenizer import TikTokenTokenizer
    from apps.aunet.data.byte_trie import build_byte_trie_from_tokenizer

    tok = TikTokenTokenizer(args.tokenizer)
    trie = build_byte_trie_from_tokenizer(tok)

    files = sorted(glob.glob(os.path.join(args.data, "*.jsonl"))) if os.path.isdir(args.data) else [args.data]
    commit, visit = {}, {}
    ccommit, cvisit = {}, {}
    seen = 0
    t0 = time.time()
    for fp in files:
        if seen >= args.max_bytes:
            break
        with open(fp, "r") as f:
            for line in f:
                if seen >= args.max_bytes:
                    break
                try:
                    txt = json.loads(line)[args.text_key]
                except Exception:
                    continue
                ba = txt.encode("utf-8", errors="ignore")
                gather(trie, ba, commit, visit, ccommit, cvisit)
                seen += len(ba)
    dt = time.time() - t0
    # serialize: marginal {hex token -> [commit, visit]}; context {hex(prev||token) -> [commit, visit]}
    # keeping only context entries with enough support (min_ctx_count) so backoff handles the rest.
    out = {tb.hex(): [commit.get(tb, 0), v] for tb, v in visit.items()}
    cout = {ck.hex(): [ccommit.get(ck, 0), v] for ck, v in cvisit.items() if v >= args.min_ctx_count}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"bytes_scanned": seen, "n_nodes": len(out), "n_ctx": len(cout),
                   "min_ctx_count": args.min_ctx_count, "stats": out, "ctx_stats": cout}, f)
    # quick summary
    tot_v = sum(visit.values()); tot_c = sum(commit.values())
    print(f"scanned {seen/1e6:.1f}MB in {dt:.0f}s | nodes={len(out)} ctx_nodes={len(cout)} | "
          f"overall commit rate {tot_c/max(tot_v,1):.3f} | wrote {args.out}")


if __name__ == "__main__":
    main()
