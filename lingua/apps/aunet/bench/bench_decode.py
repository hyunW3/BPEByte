"""Autoregressive DECODE latency benchmark: time-to-first-token (TTFT) + mean per-token
decode time (excluding the first token), on REAL DCLM text.

Companion to bench_model_forward.py / bench_llama_forward.py (forward-only, prefill-style).
This one exercises the actual KV-cached generation path:
  - family=aunet : hierarchical AU-Net/BPEByte via PackedHierarchicalCausalTransformerGenerator
                   (apps/aunet/generate.py) — includes the per-byte level-mask (regex/trie) cost.
  - family=llama : flat LMTransformer via PackedCausalTransformerGenerator (apps/main/generate.py).

Weights are RANDOM-INIT (timing is weight-independent), but decoding is TEACHER-FORCED with the
true next byte/token from the real text, so content-dependent patch boundaries (whitespace regex,
online-BPE trie) see realistic byte streams — the same reason the forward bench feeds real text.

TTFT   = pack + level-mask prefill + model prefill + first-token sample (prompt already tokenized).
decode = per-step: level-mask update (byte models) + model step + argmax sample; steps 1..gen_steps-1.

Usage (from the `lingua/` dir):
  python -m apps.aunet.bench.bench_decode config=apps/aunet/configs/aunet2_1.3B_b200.yaml \
      family=aunet real_text=~/AUNet/reports/bpb_windows.jsonl prompt_bytes=4096 gen_steps=256 \
      n_prompts=3 label=AU-Net json_out=out.jsonl
  python -m apps.aunet.bench.bench_decode config=apps/main/configs/llama_1.8B_b200.yaml \
      family=llama vocab_size=128256 real_text=... prompt_bytes=4096 gen_steps=256 label=Llama
Optional: regex_buffer=<n> caps the level-mask recompute buffer (default 0 = None = full buffer,
the generate.py default); bpe_tok=<path> repoints BPEByte's baked tokenizer path (else $AUNET_TOK).
"""

import json
import os
import socket
import statistics
import time

from omegaconf import OmegaConf
import torch

try:
    from xformers.ops.fmha.dispatch import _set_use_fa3 as _xfmr_set_use_fa3
    _xfmr_set_use_fa3(False)
except Exception:
    pass

from apps.main.generate import pack_prompts, sample_tokens
from apps.aunet.data.data import DataArgs
from lingua.tokenizer import build_tokenizer

_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def _load_windows(path, n_prompts, prompt_bytes, cont_bytes):
    """Slice n_prompts (prompt, continuation) text pairs out of the real-text corpus."""
    text = "\n".join(json.loads(l)["text"] for l in open(os.path.expanduser(path)))
    big = text.encode("utf-8")
    stride = prompt_bytes + cont_bytes + 1024
    assert len(big) >= n_prompts * stride, f"corpus too small: {len(big)} < {n_prompts * stride}"
    pairs = []
    for i in range(n_prompts):
        chunk = big[i * stride:(i + 1) * stride]
        p = chunk[:prompt_bytes].decode("utf-8", errors="ignore")
        c = chunk[prompt_bytes:prompt_bytes + cont_bytes].decode("utf-8", errors="ignore")
        pairs.append((p, c))
    return pairs


def _load_batched(path, n_sets, n_docs, doc_bytes, cont_bytes):
    """Per set: n_docs contiguous corpus rows of doc_bytes (same slicing as the forward
    benches: row i = big[i*doc_bytes:(i+1)*doc_bytes]) + each row's true continuation."""
    text = "\n".join(json.loads(l)["text"] for l in open(os.path.expanduser(path)))
    big = text.encode("utf-8")
    span = n_docs * doc_bytes + cont_bytes
    assert len(big) >= n_sets * span, f"corpus too small: {len(big)} < {n_sets * span}"
    sets = []
    for k in range(n_sets):
        base = k * span
        rows = []
        for i in range(n_docs):
            p = big[base + i * doc_bytes: base + (i + 1) * doc_bytes]
            c = big[base + (i + 1) * doc_bytes: base + (i + 1) * doc_bytes + cont_bytes]
            rows.append((p.decode("utf-8", errors="ignore"),
                         c.decode("utf-8", errors="ignore")))
        sets.append(rows)
    return sets


def _summ(xs):
    return {
        "mean": statistics.mean(xs),
        "median": statistics.median(xs),
        "p90": sorted(xs)[int(0.9 * (len(xs) - 1))],
        "min": min(xs),
        "max": max(xs),
        "n": len(xs),
    }


def main():
    assert torch.cuda.is_available(), "this benchmark needs a GPU"
    cli = OmegaConf.from_cli()
    file_cfg = OmegaConf.load(cli.config)
    del cli.config
    family = str(cli.pop("family", "aunet"))
    prompt_bytes = int(cli.pop("prompt_bytes", 4096))
    gen_steps = int(cli.pop("gen_steps", 256))
    n_prompts = int(cli.pop("n_prompts", 3))          # timed prompts (one extra warmup prompt)
    real_text = str(cli.pop("real_text"))
    json_out = str(cli.pop("json_out", "")) or None
    label = str(cli.pop("label", "")) or None
    regex_buffer = int(cli.pop("regex_buffer", 0)) or None  # None = generate.py default (full)
    bpe_tok = str(cli.pop("bpe_tok", "")) or None
    # Level routing during decode (aunet family):
    #   offline (default): use the SETTLED boundary for each forced byte, from one full-context
    #     get_levels_mask over prompt+continuation — the training-time density (BPEByte ~4.4x).
    #     The streaming get_level_mask is still CALLED each step so its (CPU) cost is charged.
    #   stream: route with the streaming value, exactly as generate.py does today. NOTE: the
    #     greedy-root parser always flags the buffer's LAST byte (flush), so under streaming
    #     BPEByte routes EVERY generated byte through the trunk (1.0x decode compression) — an
    #     implementation artifact worth measuring, but not the training boundary density.
    route = str(cli.pop("route", "offline"))
    assert route in ("offline", "stream")
    # nocache=1: BLT-style decode — NO KV cache, re-run the FULL forward over the whole prefix
    # for every generated token (plus, for byte models, the full boundary recompute any
    # cacheless decode pays). Apples-to-apples with BLT's generate_nocache / hnet --nocache.
    nocache = bool(int(cli.pop("nocache", 0)))
    # n_docs>1: batched decode at the forward-latency-table geometry (e.g. 9 docs x 8192 B for
    # byte models, 4 docs x 4096 tokens for Llama = the same ~72 KB inputs as tab:throughput_1b).
    # Docs are packed (the generators' native mode); one decode step advances every doc by one
    # token. doc_bytes / doc_tokens set the per-doc prompt size (contiguous corpus slices, same
    # slicing as the forward benches).
    n_docs = int(cli.pop("n_docs", 1))
    doc_bytes = int(cli.pop("doc_bytes", 0)) or prompt_bytes
    doc_tokens = int(cli.pop("doc_tokens", 0)) or 4096

    if n_docs > 1 and not nocache:
        # The generators build prefill BlockMasks with create_block_mask(..., _compile=False),
        # which materializes a DENSE (total_len x max_tokens) mask — ~43 GiB at the 9x8192
        # geometry. Compiled block-mask construction is block-sparse; patch it in for both
        # generate modules (harmless at any size).
        from torch.nn.attention.flex_attention import create_block_mask as _cbm
        import apps.main.generate as _mgen

        def _cbm_compiled(*a, **k):
            k.pop("_compile", None)
            return _cbm(*a, _compile=True, **k)
        _mgen.create_block_mask = _cbm_compiled
        import apps.aunet.generate as _agen
        _agen.create_block_mask = _cbm_compiled
    dtype_override = str(cli.pop("dtype", "")) or None

    data_args: DataArgs = OmegaConf.to_object(
        OmegaConf.merge(OmegaConf.structured(DataArgs()), file_cfg.get("data", {}))
    )
    dist_cfg = file_cfg.get("distributed", {})
    dtype_str = dtype_override or dist_cfg.get("model_dtype", "bf16")
    dtype = _DTYPES[dtype_str]
    # the config bakes the training host's tokenizer path; AUNET_TOK repoints it (needed for the
    # subword tokenizer; the byte tokenizer ignores its path)
    _tok_path = data_args.tokenizer.path
    if data_args.tokenizer.name != "bytes" and os.environ.get("AUNET_TOK"):
        _tok_path = os.environ["AUNET_TOK"]
    tokenizer = build_tokenizer(data_args.tokenizer.name, _tok_path)

    # continuation budget in BYTES: byte models emit 1 byte/step, subword ~5 bytes/step + margin
    cont_bytes = gen_steps * (8 if family == "llama" else 2)
    if n_docs > 1:
        _db = doc_tokens * 6 if family == "llama" else doc_bytes
        sets = _load_batched(real_text, n_prompts + 1, n_docs, _db, cont_bytes)
    else:
        pairs = _load_windows(real_text, n_prompts + 1, prompt_bytes, cont_bytes)

    torch.manual_seed(42)

    if family == "aunet":
        from apps.aunet.hierarchical import HierarchicalArgs, HierarchicalTransformer
        from apps.aunet.generate import (
            PackedHierarchicalCausalTransformerGenerator,
            PackedHierarchicalCausalTransformerGeneratorArgs,
        )
        from apps.aunet.data.regex_cutting import RegexPool

        model_args: HierarchicalArgs = OmegaConf.to_object(
            OmegaConf.merge(OmegaConf.structured(HierarchicalArgs()), file_cfg.get("model", {}), cli)
        )
        if model_args.vocab_size < 0:
            model_args.vocab_size = tokenizer.n_words
        if getattr(model_args, "patch_read_delay", 0) is None:
            model_args.patch_read_delay = 0
        # training fills max_seqlens[0] from data.seq_len (validate_train_args); here the byte
        # budget is prompt + generated (x2: the hierarchical max_gen_len setter doubles) + slack.
        # nocache: the training forward REQUIRES input length == max_seqlens[0] exactly (position
        # buffers), so pin it to prompt(+BOS)+gen and forward the fixed full length every step.
        # batched: per-doc budget (the generator's rope is re-sized to max_tokens anyway and the
        # pooling caps are bypassed in the generator path).
        model_args.max_seqlens[0] = (
            (doc_bytes if n_docs > 1 else prompt_bytes) + 1 + gen_steps if nocache
            else (doc_bytes if n_docs > 1 else prompt_bytes) + 2 * gen_steps + 128)

        _bt = bpe_tok or os.environ.get("AUNET_TOK")
        if _bt and getattr(data_args.regex, "bpe_tokenizer_path", None):
            data_args.regex.bpe_tokenizer_path = _bt
        regex_pool = RegexPool(data_args.regex)

        model = HierarchicalTransformer(model_args).to("cuda").to(dtype)
        model.init_weights()
        model.eval()

        gen_cfg = PackedHierarchicalCausalTransformerGeneratorArgs(
            temperature=0.0,
            max_gen_len=gen_steps,                       # setter x2's internally
            max_tokens=(n_docs * (doc_bytes + 1 + 2 * gen_steps) + 128) if n_docs > 1
            else (prompt_bytes + 2 * gen_steps + 128),
            dtype=dtype_str if dtype_str in ("fp32", "bf16") else "bf16",
        )
        gen_cfg.regex_buffer_size = regex_buffer
        gen_cfg.use_regex_for_level_mask = False          # regex/trie path (deployment boundaries)
        gen = PackedHierarchicalCausalTransformerGenerator(gen_cfg, model, tokenizer, regex_pool)
        print(f"[bench_decode] generator = {type(gen).__name__}", flush=True)

        # fixed-size prompts (constant shapes -> flex prefill kernel compiled once at warmup)
        if n_docs > 1:
            prompt_sets = []
            for rows in sets:
                enc = [(tokenizer.encode(p, add_bos=True, add_eos=False),
                        tokenizer.encode(c, add_bos=False, add_eos=False)
                        [: (2 * gen_steps if nocache else gen_steps)])
                       for p, c in rows]
                prompt_sets.append(enc)
            plen = min(len(p) for s in prompt_sets for p, _ in s)
            prompts = [[(p[:plen], f) for p, f in s] for s in prompt_sets]
        else:
            prompts = []
            for p_str, c_str in pairs:
                p_toks = tokenizer.encode(p_str, add_bos=True, add_eos=False)
                f_toks = tokenizer.encode(c_str, add_bos=False, add_eos=False)
                f_toks = f_toks[: (2 * gen_steps if nocache else gen_steps)]
                prompts.append((p_toks, f_toks))
            plen = min(len(p) for p, _ in prompts)
            prompts = [(p[:plen], f) for p, f in prompts]

        @torch.inference_mode()

        def run_prompt(unit):
            p_toks, forced = unit
            forced = forced[:gen_steps]
            # settled (full-context) boundaries for the continuation — the training density
            settled = regex_pool.get_levels_mask(list(p_toks) + list(forced))
            settled = settled.tolist() if torch.is_tensor(settled) else list(settled)

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            packed, lengths = pack_prompts([p_toks])
            packed, lengths = packed.cuda(), lengths.cuda()
            lm = gen.regex_pool.get_levels_mask_prefill(
                [p_toks], size=gen.regex_buffer_size, force_first=True)
            lm = torch.tensor(lm, dtype=torch.long).unsqueeze(0).cuda()
            prompt_logits, features = gen.prefill(packed.unsqueeze(0), lengths, lm)
            first = sample_tokens(prompt_logits, 0.0)[:, lengths.cumsum(0) - 1]
            torch.cuda.synchronize()
            ttft_ms = (time.perf_counter() - t0) * 1e3
            del first  # teacher-forced below

            cur = torch.tensor([[forced[0]]], dtype=torch.long, device="cuda")
            mask_ms, model_ms, sample_ms = [], [], []
            boundaries = stream_boundaries = 0
            for i in range(1, len(forced)):
                t1 = time.perf_counter()
                level_mask = gen.get_level_mask(cur, features).unsqueeze(0)
                t2 = time.perf_counter()
                stream_boundaries += int(level_mask.max().item() > 0)
                if route == "offline":
                    level_mask = torch.tensor(
                        [[settled[len(p_toks) + i - 1]]], dtype=torch.long, device="cuda")
                next_logits, features = gen.generate_next_token(cur, level_mask)
                torch.cuda.synchronize()
                t3 = time.perf_counter()
                _ = sample_tokens(next_logits.clone(), 0.0)
                torch.cuda.synchronize()
                t4 = time.perf_counter()
                mask_ms.append((t2 - t1) * 1e3)
                model_ms.append((t3 - t2) * 1e3)
                sample_ms.append((t4 - t3) * 1e3)
                boundaries += int(level_mask.max().item() > 0)
                cur = torch.tensor([[forced[i]]], dtype=torch.long, device="cuda")
            return ttft_ms, mask_ms, model_ms, sample_ms, (boundaries, stream_boundaries)

        if n_docs > 1:
            @torch.inference_mode()
            def run_prompt(rows):  # noqa: F811 — batched (packed-docs) variant
                p_list = [p for p, _ in rows]
                f_list = [f[:gen_steps] for _, f in rows]
                settled = []
                for p, f in zip(p_list, f_list):
                    s = regex_pool.get_levels_mask(list(p) + list(f))
                    settled.append(s.tolist() if torch.is_tensor(s) else list(s))

                torch.cuda.synchronize()
                t0 = time.perf_counter()
                packed, lengths = pack_prompts(p_list)
                packed, lengths = packed.cuda(), lengths.cuda()
                lm = gen.regex_pool.get_levels_mask_prefill(
                    p_list, size=gen.regex_buffer_size, force_first=True)
                lm = torch.tensor(lm, dtype=torch.long).unsqueeze(0).cuda()
                prompt_logits, features = gen.prefill(packed.unsqueeze(0), lengths, lm)
                first = sample_tokens(prompt_logits, 0.0)[:, lengths.cumsum(0) - 1]
                torch.cuda.synchronize()
                ttft_ms = (time.perf_counter() - t0) * 1e3
                del first  # teacher-forced below
                if features is not None:
                    features = features[:, lengths.cumsum(0) - 1]

                cur = torch.tensor([[f[0] for f in f_list]], dtype=torch.long, device="cuda")
                mask_ms, model_ms, sample_ms = [], [], []
                boundaries = stream_boundaries = 0
                for i in range(1, gen_steps):
                    t1 = time.perf_counter()
                    level_mask = gen.get_level_mask(cur, features).unsqueeze(0)
                    t2 = time.perf_counter()
                    stream_boundaries += int((level_mask > 0).sum().item())
                    if route == "offline":
                        level_mask = torch.tensor(
                            [[s[plen + i - 1] for s in settled]],
                            dtype=torch.long, device="cuda")
                    next_logits, features = gen.generate_next_token(cur, level_mask)
                    torch.cuda.synchronize()
                    t3 = time.perf_counter()
                    _ = sample_tokens(next_logits.clone(), 0.0)
                    torch.cuda.synchronize()
                    t4 = time.perf_counter()
                    mask_ms.append((t2 - t1) * 1e3)
                    model_ms.append((t3 - t2) * 1e3)
                    sample_ms.append((t4 - t3) * 1e3)
                    boundaries += int((level_mask > 0).sum().item())
                    cur = torch.tensor([[f[i] for f in f_list]], dtype=torch.long,
                                       device="cuda")
                return ttft_ms, mask_ms, model_ms, sample_ms, (boundaries, stream_boundaries)

        if nocache:
            # The training forward path runs MaxSumMask in every transition down(); its
            # `.squeeze()` drops the batch dim at bsz=1 and crashes (why bench_model_forward
            # requires bsz>=2). Make it batch-safe: identical result for bsz>=2, works at bsz=1.
            from apps.aunet.hierarchical import MaxSumMask

            def _msm_forward(self, mask):
                idxs = (~mask).reshape(mask.shape[0], -1).int().argsort(stable=True)
                return idxs[:, : self.numel]
            MaxSumMask.forward = _msm_forward

            @torch.inference_mode()

            def run_prompt(unit):  # noqa: F811 — nocache variant shadows the cached one
                rows = unit if n_docs > 1 else [unit]
                # The training forward needs input length == max_seqlens[0] EXACTLY, so we run the
                # fixed full length (prompt+gen) every step and read logits at the current position
                # — causally identical to a prefix forward (all levels attend causally; later
                # boundaries can't affect earlier logits), cost constant (<=6% overcount vs the
                # true growing prefix). Per-step boundary recompute charged per row on the prefix.
                need = model_args.max_seqlens[0]
                fulls, settleds = [], []
                for p_toks, forced in rows:
                    full = (list(p_toks) + list(forced))[:need]
                    assert len(full) == need, (len(full), need)
                    s = regex_pool.get_levels_mask(full)
                    fulls.append(full)
                    settleds.append(s.tolist() if torch.is_tensor(s) else list(s))
                toks = torch.tensor(fulls, dtype=torch.long, device="cuda")
                lm = torch.tensor(settleds, dtype=torch.long, device="cuda")
                tgt = torch.zeros_like(toks)
                plen = len(rows[0][0])
                ttft_ms = None
                mask_ms, model_ms, sample_ms = [], [], []
                boundaries = 0
                for j in range(gen_steps):
                    L = plen + j
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    for full in fulls:                       # boundary recompute, paid per row
                        _ = regex_pool.get_levels_mask(full[:L])
                    t1 = time.perf_counter()
                    logits = model(toks, lm, tgt, torch.zeros_like(lm),
                                   return_logits=True, attn_impl="sdpa")
                    torch.cuda.synchronize()
                    t2 = time.perf_counter()
                    _ = logits[:, L - 1].argmax(-1)
                    torch.cuda.synchronize()
                    t3 = time.perf_counter()
                    if j == 0:
                        ttft_ms = (t3 - t0) * 1e3
                    else:
                        mask_ms.append((t1 - t0) * 1e3)
                        model_ms.append((t2 - t1) * 1e3)
                        sample_ms.append((t3 - t2) * 1e3)
                        boundaries += sum(int(s[L - 1] > 0) for s in settleds)
                return ttft_ms, mask_ms, model_ms, sample_ms, (boundaries, boundaries)

    elif family == "llama":
        from apps.main.transformer import LMTransformer, LMTransformerArgs
        from apps.main.generate import (
            PackedCausalTransformerGenerator,
            PackedCausalTransformerGeneratorArgs,
        )

        margs: LMTransformerArgs = OmegaConf.to_object(
            OmegaConf.merge(OmegaConf.structured(LMTransformerArgs()), file_cfg.get("model", {}), cli)
        )
        if margs.vocab_size < 0:
            margs.vocab_size = tokenizer.n_words
        # token-count budget: prompt tokens + generated + slack; rope/kv sized to this
        prompt_toks_target = max(64, int(prompt_bytes / 4.5))
        if n_docs > 1:
            max_tokens = n_docs * (doc_tokens + gen_steps) + 128
        else:
            max_tokens = prompt_toks_target + gen_steps + 128
        margs.max_seqlen = max_tokens

        model = LMTransformer(margs).to("cuda").to(dtype)
        try:
            model.init_weights()
        except Exception:
            model.reset_parameters()
        if hasattr(model, "rope_embeddings"):
            model.rope_embeddings.reset_parameters()
        model.eval()

        gen_cfg = PackedCausalTransformerGeneratorArgs(
            temperature=0.0,
            max_gen_len=gen_steps,
            max_tokens=max_tokens,
            dtype=dtype_str if dtype_str in ("fp32", "bf16") else "bf16",
        )
        gen = PackedCausalTransformerGenerator(gen_cfg, model, tokenizer)

        if n_docs > 1:
            # each row: one long encode; prompt = first doc_tokens tokens, forced continuation =
            # the next gen_steps tokens of the SAME encode (no re-tokenization boundary issues)
            prompts = []
            for rows in sets:
                enc_rows = []
                for p_str, _c in rows:
                    enc = tokenizer.encode(p_str, add_bos=True, add_eos=False)
                    assert len(enc) >= doc_tokens + gen_steps, len(enc)
                    enc_rows.append((enc[:doc_tokens], enc[doc_tokens:doc_tokens + gen_steps]))
                prompts.append(enc_rows)
            plen = doc_tokens
        else:
            # fixed token-length prompts for constant prefill shape (trim from the LEFT so the
            # prompt still abuts its true continuation)
            prompts = []
            for p_str, c_str in pairs:
                p_toks = tokenizer.encode(p_str, add_bos=True, add_eos=False)
                f_toks = tokenizer.encode(c_str, add_bos=False, add_eos=False)[:gen_steps]
                prompts.append((p_toks, f_toks))
            plen = min(min(len(p) for p, _ in prompts), prompt_toks_target)
            prompts = [([p[0]] + p[len(p) - plen + 1:], f) for p, f in prompts]

        @torch.inference_mode()

        def run_prompt(unit):
            p_toks, forced = unit
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            packed, lengths = pack_prompts([p_toks])
            packed, lengths = packed.cuda(), lengths.cuda()
            prompt_logits = gen.prefill(packed.unsqueeze(0), lengths)
            first = sample_tokens(prompt_logits, 0.0)[:, lengths.cumsum(0) - 1]
            torch.cuda.synchronize()
            ttft_ms = (time.perf_counter() - t0) * 1e3
            del first

            cur = torch.tensor([[forced[0]]], dtype=torch.long, device="cuda")
            mask_ms, model_ms, sample_ms = [], [], []
            for i in range(1, len(forced)):
                t2 = time.perf_counter()
                next_logits = gen.generate_next_token(cur)
                torch.cuda.synchronize()
                t3 = time.perf_counter()
                _ = sample_tokens(next_logits.clone(), 0.0)
                torch.cuda.synchronize()
                t4 = time.perf_counter()
                mask_ms.append(0.0)
                model_ms.append((t3 - t2) * 1e3)
                sample_ms.append((t4 - t3) * 1e3)
                cur = torch.tensor([[forced[i]]], dtype=torch.long, device="cuda")
            return ttft_ms, mask_ms, model_ms, sample_ms, (0, 0)

        if n_docs > 1:
            @torch.inference_mode()
            def run_prompt(rows):  # noqa: F811 — batched (packed-docs) variant
                p_list = [p for p, _ in rows]
                f_list = [f for _, f in rows]
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                packed, lengths = pack_prompts(p_list)
                packed, lengths = packed.cuda(), lengths.cuda()
                prompt_logits = gen.prefill(packed.unsqueeze(0), lengths)
                first = sample_tokens(prompt_logits, 0.0)[:, lengths.cumsum(0) - 1]
                torch.cuda.synchronize()
                ttft_ms = (time.perf_counter() - t0) * 1e3
                del first

                cur = torch.tensor([[f[0] for f in f_list]], dtype=torch.long, device="cuda")
                mask_ms, model_ms, sample_ms = [], [], []
                for i in range(1, gen_steps):
                    t2 = time.perf_counter()
                    next_logits = gen.generate_next_token(cur)
                    torch.cuda.synchronize()
                    t3 = time.perf_counter()
                    _ = sample_tokens(next_logits.clone(), 0.0)
                    torch.cuda.synchronize()
                    t4 = time.perf_counter()
                    mask_ms.append(0.0)
                    model_ms.append((t3 - t2) * 1e3)
                    sample_ms.append((t4 - t3) * 1e3)
                    cur = torch.tensor([[f[i] for f in f_list]], dtype=torch.long,
                                       device="cuda")
                return ttft_ms, mask_ms, model_ms, sample_ms, (0, 0)

        if nocache:
            @torch.inference_mode()
            def run_prompt(unit):  # noqa: F811 — nocache variant shadows the cached one
                rows = unit if n_docs > 1 else [unit]
                full_t = torch.tensor([list(p) + list(f) for p, f in rows],
                                      dtype=torch.long, device="cuda")
                plen = len(rows[0][0])
                ttft_ms = None
                mask_ms, model_ms, sample_ms = [], [], []
                for j in range(gen_steps):
                    L = plen + j
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    logits = model(full_t[:, :L], attn_impl="sdpa")
                    torch.cuda.synchronize()
                    t2 = time.perf_counter()
                    _ = logits[:, -1].argmax(-1)
                    torch.cuda.synchronize()
                    t3 = time.perf_counter()
                    if j == 0:
                        ttft_ms = (t3 - t0) * 1e3
                    else:
                        mask_ms.append(0.0)
                        model_ms.append((t2 - t0) * 1e3)
                        sample_ms.append((t3 - t2) * 1e3)
                return ttft_ms, mask_ms, model_ms, sample_ms, (0, 0)

    else:
        raise ValueError(f"unknown family={family}")

    n_params = sum(p.numel() for p in model.parameters())
    plen_actual = plen
    print(f"config={file_cfg.get('name','?')}  family={family}  params={n_params:,}  dtype={dtype}"
          + ("  [NOCACHE decode]" if nocache else "")
          + (f"  [BATCHED x{n_docs} docs]" if n_docs > 1 else ""))
    print(f"prompt={plen_actual} toks/doc x {n_docs} docs  gen_steps={gen_steps}  "
          f"timed_prompts={n_prompts} (+1 warmup)  regex_buffer={regex_buffer}")

    # warmup prompt (kernel/flex compile; untimed)
    run_prompt(prompts[0])

    ttfts, all_mask, all_model, all_sample = [], [], [], []
    all_bnd = all_stream_bnd = n_steps = 0
    for unit in prompts[1:]:
        ttft_ms, mask_ms, model_ms, sample_ms, (bnd, sbnd) = run_prompt(unit)
        ttfts.append(ttft_ms)
        all_mask += mask_ms
        all_model += model_ms
        all_sample += sample_ms
        all_bnd += bnd
        all_stream_bnd += sbnd
        n_steps += len(model_ms)

    step_tot = [m + g + s for m, g, s in zip(all_mask, all_model, all_sample)]
    tot, msk, mdl, smp = _summ(step_tot), _summ(all_mask), _summ(all_model), _summ(all_sample)
    ttft = _summ(ttfts)
    # boundary counts are per ROW-step (n_docs rows advance each batch step)
    row_steps = n_steps * n_docs
    dec_comp = (row_steps / all_bnd) if all_bnd else None
    stream_comp = (row_steps / all_stream_bnd) if all_stream_bnd else None

    print(f"\nTTFT (prefill {plen_actual} toks -> 1st token):  "
          f"mean {ttft['mean']:.1f} ms   median {ttft['median']:.1f} ms   (n={ttft['n']})")
    print(f"per-token decode (excl. 1st token, n={tot['n']} steps):")
    print(f"  total      mean {tot['mean']:7.2f} ms   median {tot['median']:7.2f}   p90 {tot['p90']:7.2f}")
    print(f"  level-mask mean {msk['mean']:7.2f} ms   median {msk['median']:7.2f}   (regex/trie, CPU)")
    print(f"  model      mean {mdl['mean']:7.2f} ms   median {mdl['median']:7.2f}")
    print(f"  sample     mean {smp['mean']:7.2f} ms   median {smp['median']:7.2f}")
    if dec_comp:
        print(f"  decode-time compression (routed, {route}): {dec_comp:.2f}x "
              f"({all_bnd}/{row_steps} boundary row-steps)")
    if stream_comp:
        print(f"  decode-time compression (streaming parser): {stream_comp:.2f}x "
              f"({all_stream_bnd}/{row_steps})")
    print(f"  -> steps/s: {1e3 / tot['mean']:.1f}   tokens/s (all {n_docs} docs): "
          f"{n_docs * 1e3 / tot['mean']:.1f}")

    if json_out:
        rec = {
            "model": label or file_cfg.get("name", "?"),
            "family": family,
            "host": socket.gethostname(),
            "gpu": torch.cuda.get_device_name(0),
            "config": file_cfg.get("name", "?"),
            "params": n_params,
            "dtype": dtype_str,
            "prompt_bytes": prompt_bytes,
            "prompt_toks": plen_actual,
            "gen_steps": gen_steps,
            "n_prompts": n_prompts,
            "regex_buffer": regex_buffer,
            "real_text": real_text,
            "ttft_ms": ttft,
            "decode_ms": tot,
            "decode_mask_ms": msk,
            "decode_model_ms": mdl,
            "decode_sample_ms": smp,
            "route": route,
            "nocache": nocache,
            "n_docs": n_docs,
            "doc_bytes": doc_bytes if (n_docs > 1 and family == "aunet") else None,
            "doc_tokens": doc_tokens if (n_docs > 1 and family == "llama") else None,
            "decode_compression": dec_comp,
            "decode_compression_stream": stream_comp,
            "steady_tok_s": 1e3 / tot["mean"],
        }
        with open(json_out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"  wrote JSON record -> {json_out}")


if __name__ == "__main__":
    main()
