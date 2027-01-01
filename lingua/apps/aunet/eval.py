# Copyright (c) Meta Platforms, Inc. and affiliates.

# Cap CPU thread pools BEFORE torch / tiktoken(rayon) / lm-eval import. Uncapped, each byte-eval
# process spawns ~68 spinning intra-op threads on this 72-core box -> oversubscription thrash and
# ~0% GPU util. setdefault: values exported by the launch scripts take precedence.
import os as _os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "RAYON_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    _os.environ.setdefault(_v, "8")
_os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime
import json
import logging
import math
import os

# Byte models generate bytes, but lm-eval counts subword tokens. Scale generation-length
# budgets by this many bytes per token so generated answers are not truncated (DCLM ~4.8;
# rounded up for headroom). Tunable if the truncation guard in generate_until fires.
GEN_BYTES_PER_TOKEN = 6
from pathlib import Path
from lm_eval.api.instance import Instance
from lm_eval.api.model import LM
from typing import Any, List, Optional, Tuple, Union
from lm_eval import simple_evaluate
from lm_eval.tasks import TaskManager
from lm_eval.utils import handle_non_serializable
from omegaconf import OmegaConf
import torch
# B200/Blackwell (sm_100): disable xformers flash-attn3 (sm_90 only kernels in 0.0.30)
from xformers.ops.fmha.dispatch import _set_use_fa3 as _xfmr_set_use_fa3
_xfmr_set_use_fa3(False)
from apps.aunet.generate import (
    PackedHierarchicalCausalTransformerGenerator,
    PackedHierarchicalCausalTransformerGeneratorArgs,
    load_consolidated_model_and_tokenizer,
)
from apps.aunet.hierarchical import HierarchicalTransformer, HierarchicalArgs
from apps.aunet.eval_noise import expand_noise_tasks, summarize_noise
from apps.aunet.eval_noise_gen import expand_noise_tasks_gen, summarize_noise_gen
from apps.aunet.eval_cute import expand_cute_tasks, summarize_cute
from apps.aunet.eval_typo import expand_typo_tasks, summarize_typo
from apps.aunet.eval_typo_ds import expand_typo_ds_tasks, summarize_typo_ds
from apps.aunet.eval_g2p import expand_g2p_tasks  # CMUdict G2P proxy (BLT Table 3 phonology row)
from apps.aunet.eval_pbp import pop_pbp_sentinel, run_pbp, load_items  # PBP (cut-point BPC)
from apps.aunet.eval_pbp_mc import pop_pbp_mc_sentinel, run_pbp_mc  # PBP — MCQ boundary (Exp B)
from apps.aunet.eval_despace_mc import pop_despace_mc_sentinel, run_despace_mc  # despace — MCQ prompt space-strip
from apps.aunet.eval_brittle_mc import pop_brittle_mc_sentinel, run_brittle_mc  # BrittleBench-style prompt perturbations
from lingua.args import dump_config
from lingua.checkpoint import CONSOLIDATE_FOLDER, consolidate_checkpoints
from lingua.data import init_choice_state, setup_sources
from lingua.distributed import (
    DistributedArgs,
    dist_mean_dict,
    get_global_rank,
    get_world_size,
    setup_torch_distributed,
)

EVAL_FOLDER_NAME = "{:010d}"

logger = logging.getLogger()


@dataclass
class LMHarnessArgs:
    tasks: Optional[List[Any]] = None
    num_fewshot: Optional[int] = None
    device: Optional[str] = None
    use_cache: Optional[str] = None
    cache_requests: bool = False
    rewrite_requests_cache: bool = False
    delete_requests_cache: bool = False
    limit: Optional[Union[int, float]] = None
    bootstrap_iters: int = 100000
    check_integrity: bool = False
    write_out: bool = False
    log_samples: bool = True
    system_instruction: Optional[str] = None
    apply_chat_template: Union[bool, str] = False
    fewshot_as_multiturn: bool = False
    gen_kwargs: Optional[str] = None
    verbosity: str = "INFO"
    predict_only: bool = False
    random_seed: int = 0
    numpy_random_seed: int = 1234
    torch_random_seed: int = 1234
    fewshot_random_seed: int = 1234
    # Allow lm-eval to execute model-generated code for code benchmarks (mbpp/humaneval).
    # Required by simple_evaluate for those tasks; also needs HF_ALLOW_CODE_EVAL=1 in the env.
    confirm_run_unsafe_code: bool = False
    # Directory of custom lm-eval task YAMLs to register (e.g. the FLORES-200 tasks under
    # lingua/eval_tasks/flores). Passed to a TaskManager(include_path=...) at eval time.
    include_path: Optional[str] = None

@dataclass
class ValidationArgs:
    max_steps: Optional[int] = None # If None the whole validation file is used -> /!\ This number of steps is gpu dependent (100 max steps on 8 gpus = 800 steps on 1 gpu)
    use_val_from_train_src: bool = True # Use the validation set from training sources
    root_dir: str = ""
    sources: List[str] = field(default_factory=list) # Other sources to eval on

@dataclass
class EvalArgs:
    name: str = "evals"
    dump_dir: Optional[str] = None
    metric_log_dir: Optional[str] = None
    ckpt_dir: str = ""
    generator: PackedHierarchicalCausalTransformerGeneratorArgs = field(
        default_factory=PackedHierarchicalCausalTransformerGeneratorArgs
    )
    harness: Optional[LMHarnessArgs] = field(default_factory=LMHarnessArgs)
    validation: Optional[ValidationArgs] = field(default_factory=ValidationArgs)

    wandb: Optional[Any] = None

    global_step: Optional[int] = None  # for in-training evaluation

    # Language-adaptive patching: override the BPEByte patch-boundary tokenizer at eval time
    # (e.g. swap the trained llama3 tokenizer for another HF tokenizer) WITHOUT
    # retraining. None -> keep the checkpoint's tokenizer. kind: "tiktoken"|"hf" (auto if None).
    regex_bpe_tokenizer_path: Optional[str] = None
    regex_bpe_tokenizer_kind: Optional[str] = None
    # Boundary STRATEGY override at eval (e.g. "char1" = per-codepoint, "word1" = regex-cutting) on the
    # SAME trained byte model — for the AU-Net word-vs-char boundary-swap ablation. None -> keep trained.
    regex_strategy_override: Optional[str] = None
    # Surgical vocab AUGMENT (not swap): add a 2nd tokenizer's tokens (optionally filtered to a
    # unicode range "LO-HI" hex) on top of the primary trie. e.g. add BLOOM Telugu word tokens onto
    # llama3 -> English keeps llama3 boundaries, Telugu gets word patches. Use with force_bpe_online_mode.
    regex_bpe_augment_tokenizer_path: Optional[str] = None
    regex_bpe_augment_unicode_range: Optional[str] = None

    # Leak-free re-scoring: force CAUSAL streaming boundaries at eval, overriding the checkpoint's
    # training scheme. "greedy" = no-backtracking (zero rollback). Removes the offline/full-sequence
    # boundary leakage from MC loglikelihood scoring. None -> keep the checkpoint's scheme.
    force_bpe_online_mode: Optional[str] = None
    # Artifacts for forced modes that need them: distilled (V5) needs the npz; prefix_free (V6)
    # needs the vocab. None -> fall back to the checkpoint's configured path.
    force_bpe_distill_path: Optional[str] = None
    force_bpe_prefix_free_vocab_path: Optional[str] = None

    # Loglikelihood-only: force each answer (continuation) into ONE patch with no internal
    # boundary, so the byte-trie cannot backtrack/split it. Scores the answer as a single local
    # patch (a control for "does answer segmentation/backtracking affect the score"). False -> off.
    atomic_answer_loglikelihood: bool = False

    # Flip the EXISTING online pool's byte-trie mode in place (no pool rebuild, so it avoids the
    # force_bpe_online_mode deadlock). "greedy" = no backtracking. Only affects bpe_online models;
    # offline (real-BPE) models ignore it. None -> keep the checkpoint's mode.
    force_online_mode_inplace: Optional[str] = None

    # Loglikelihood-only hybrid: tokenize the question/context with bt (backtracking allowed) and
    # the answer/continuation with greedy (causal, no backtracking). The methodologically correct
    # "greedy on the answer" eval (the context is fully available; only the answer is generated
    # causally). Only meaningful for bpe_online models. False -> off.
    answer_greedy_loglikelihood: bool = False

    # Faithful eval for a HYBRID prefill/decode model: question=OFFLINE real-BPE (its prefill regime),
    # answer=greedy (its decode regime). Mirrors answer_greedy but tokenizes the question offline
    # instead of bt. Only meaningful for bpe_online/hybrid models. False -> off.
    offline_question_loglikelihood: bool = False

    # Greedy-question (a root_greedy/C_online model's NATIVE regime): question=greedy, answer=greedy.
    # Completes the question-tokenization axis {greedy, bt, offline} for the trained×tokenizer matrix.
    greedy_question_loglikelihood: bool = False

    # Faithful eval for an "offline_root" prefill hybrid model: question = offline real-BPE with ROOT
    # placement (token-start boundaries), answer greedy. Mirrors offline_question, root-shifted.
    offline_root_question_loglikelihood: bool = False

    # Loglikelihood-only: like answer_greedy (question=bt, answer=greedy) PLUS the committed-mask
    # (gap=0) repeat_idx correction in prefill -> removes the 1-byte before_root lookahead leak on
    # the answer (the greedy boundary at byte e-1 needs dead-end byte e; committed scoring makes the
    # boundary byte read the previous *committed* patch instead). repeat_idx[t] = cumsum[t]-mask[t]
    # for answer-region positions. Truly leak-free answer scoring. False -> off.
    committed_answer_loglikelihood: bool = False

    # REMOVED (2026-10-05): the bt-committed answer-scoring device. The field is kept, and must
    # stay False, only so the ~600 archived eval configs under main/ and runs/ that carry
    # `bt_committed_answer_loglikelihood: false` still load -- eval.py merges the file config into
    # `OmegaConf.structured(EvalArgs())`, which raises ConfigKeyError on an unknown key. No config
    # in the repo ever set it True, so removing the machinery changes no past result.
    bt_committed_answer_loglikelihood: bool = False      # deprecated no-op; True is rejected

    # Loglikelihood-only: question=bt, answer tokenized with the CAUSAL root-statistics mode (the
    # P(commit|node) table gathered from the training corpus via apps.aunet.data.bpe_root_stats).
    # Leak-free before_root boundaries with NO next-byte lookahead and NO retraining -- the model
    # still reads normal cumsum patches (matched to training), only the boundary DECISION is causal.
    root_stats_answer_loglikelihood: bool = False
    root_stats_path: Optional[str] = None         # json produced by apps.aunet.data.bpe_root_stats
    root_stats_threshold: float = 0.5             # commit (go to root) iff P(commit|node) >= thr

    # MATCHED eval for committed-view-TRAINED models (e.g. v1_committed): score the whole sequence
    # with bt boundaries + the streaming-bt committed index (margin 2) as repeat_idx for BOTH gather
    # and position, replicating committed-view training. Removes the train/eval mismatch that the
    # standard as-if-complete eval imposes on a committed-trained model. Leak-free + causal.
    committed_view_loglikelihood: bool = False

    # Prompt Boundary Problem eval (sentinel "pbp"): path to a JSONL of {stratum, prefix, boundary,
    # word} items produced by apps.aunet.data.pbp_gen (corpus-scale cut points). None -> the small
    # curated set baked into eval_pbp.PBP_ITEMS.
    pbp_items_path: Optional[str] = None


def all_dicts_same(dict_list):
    if not dict_list:  # Check if the list is empty
        return True

    # Compare each dictionary to the first one
    first_dict = dict_list[0]
    return all(d == first_dict for d in dict_list)


class MockAccelerator:
    def gather(self, tensor):
        l = [torch.zeros_like(tensor) for _ in range(get_world_size())]
        torch.distributed.all_gather(l, tensor)
        return torch.stack(l)

    def wait_for_everyone(self):
        torch.distributed.barrier()


# Light wrapper around generator for lm-eval harness
class EvalHarnessLM(LM):
    def __init__(self, generator):
        super().__init__()
        self.generator = generator
        self.accelerator = MockAccelerator()
        self._rank = get_global_rank()
        self._world_size = get_world_size()
        self._device = generator.device

    def all_gather(self, tensor):
        # lm-eval's distributed request padding calls lm.all_gather and expects a
        # [world_size]-shaped tensor. The LM base class default is a no-op, which
        # collapses a 0-dim count tensor to a scalar (breaking max()/indexing).
        return self.accelerator.gather(tensor)

    def gather_object(self, obj, dst=0):
        # lm-eval's evaluate() gathers each rank's per-doc metrics/samples with
        # lm.gather_object() before scoring. The LM base default returns [obj] (LOCAL
        # ONLY), so under N-way data parallelism only rank 0's 1/N shard gets scored
        # (e.g. limit=50 over 4 ranks -> metrics over ~13 docs). Gather from every rank
        # so the full `limit` is scored. Returns a length-world_size list on all ranks.
        ws = get_world_size()
        if ws == 1:
            return [obj]
        out = [None for _ in range(ws)]
        torch.distributed.all_gather_object(out, obj)
        return out

    def generate_until(self, requests: List[Instance]) -> List[str]:
        # lm-eval batches generate_until requests from MANY tasks together, each with its
        # own gen args (until, max_gen_toks, sampling). Group by gen args and generate each
        # group with its own settings, then reassemble in the original request order.
        results: List[Optional[str]] = [None] * len(requests)
        groups = defaultdict(list)  # gen-arg key -> [(orig_idx, prompt)]
        gen_args_by_key = {}
        for i, req in enumerate(requests):
            prompt, ga = req.args
            key = json.dumps(
                {k: ga.get(k) for k in ("until", "temperature", "top_p", "top_k", "max_gen_toks", "do_sample")},
                sort_keys=True, default=str,
            )
            groups[key].append((i, prompt))
            gen_args_by_key[key] = ga
        # BPEByte (any `bpe_*` patch strategy): generation must use the before-root patch
        # boundaries the model trained on. The cached path can't (a generated byte's boundary
        # needs lookahead, and corrections require re-pooling cached patches), so route through
        # the re-prefill online loop, which is correct. _generate_until_online now
        # chunks prompts to fit max_tokens so large/long-prompt batches don't overflow.
        strat = getattr(self.generator.regex_pool, "strategy", {}) or {}
        is_bpe = any(str(k).startswith("bpe") for k in strat)
        # root_greedy online arm (bpe_online, greedy, root): always the cached path with the
        # incremental trie cursor (RegexPool._inc_parse_ok), which reproduces the EXACT causal
        # training boundaries; the online loop would commit each boundary one token-end late.
        # Every other bpe arm keeps the online loop.
        pool = self.generator.regex_pool
        inc_bpe = is_bpe and bool(getattr(pool, "_inc_parse_ok", lambda: False)())
        if is_bpe and not inc_bpe:
            return self._generate_until_online(requests, groups, gen_args_by_key)
        for key, items in groups.items():
            ga = gen_args_by_key[key]
            until = ga.get("until", [])
            # Honor lm-eval's per-task generation length so answers are not truncated.
            # BYTE model: lm-eval counts subword tokens, but we generate bytes (~5-6 bytes/
            # token on DCLM), so scale up or the answer is cut short. The generator's
            # max_gen_len setter additionally x2's the value (apps/aunet/generate.py), so we
            # divide by 2 to land at GEN_BYTES_PER_TOKEN effective bytes per requested token.
            max_gen_toks = ga.get("max_gen_toks", 256)
            self.generator.max_gen_len = math.ceil(max_gen_toks * GEN_BYTES_PER_TOKEN / 2)
            self.generator.temperature = ga.get("temperature", 0.0)
            self.generator.top_p = ga.get("top_p", None)
            self.generator.top_k = ga.get("top_k", None)
            self.generator.until = until
            # CRITICAL: max_until_size is set once in the generator __init__ (when until was
            # empty -> 1) and is NOT recomputed when until changes. Without this, the stop-
            # detection window is 1 byte, so multi-char stops ("Question:", "\n\n") never match
            # and the byte model never stops -> rambles to max_gen_len (truncation). Recompute it.
            self.generator.max_until_size = max((len(e) for e in until), default=1)
            prompts = [p for _, p in items]
            if inc_bpe:
                gens = self._generate_inc_chunked(prompts)
            else:
                gens, _, _ = self.generator.generate(prompts)
            # Truncation guard: with stop sequences, a generation containing none of them
            # almost certainly hit max_gen_len (answer truncated) -> raise GEN_BYTES_PER_TOKEN.
            if until:
                n_trunc = sum(1 for g in gens if not any(e in g for e in until))
                if n_trunc:
                    logger.warning(
                        f"generate_until: {n_trunc}/{len(gens)} byte-generations reached "
                        f"max_gen_len without a stop sequence (possible answer truncation; "
                        f"max_gen_toks={max_gen_toks}, bytes/token={GEN_BYTES_PER_TOKEN})"
                    )
            for (idx, _), g in zip(items, gens):
                for e in until:
                    g = g.replace(e, "")
                results[idx] = g
        return results

    def _generate_inc_chunked(self, prompts: List[str]) -> List[str]:
        """Cached generation for the root_greedy arm, packed so each chunk fits BOTH the byte
        budget (max_tokens) and the patch transformer (trunk.max_seqlen). The cache pads every row
        by max_gen_len at the patch level too, so that padding is budgeted per row. A prompt whose
        own patches cannot fit is cut from the front at a patch boundary (as _generate_until_online)."""
        gen = self.generator
        tok, pool = gen.tokenizer, gen.regex_pool
        g = int(gen.max_gen_len)                                     # internal (setter x2) length
        max_tokens = getattr(gen, "max_tokens", None) or 16384
        try:
            patch_limit = int(gen.model.trunk.max_seqlen)
        except Exception:
            patch_limit = None
        MARGIN = 32
        rows = []
        for p in prompts:
            pb = tok.encode(p, add_bos=False, add_eos=False)
            npc = sum(1 for x in (pool.get_levels_mask(pb) if pb else []) if x > 0) + 1   # +BOS
            if patch_limit and npc + g + MARGIN > patch_limit:
                lm = pool.get_levels_mask(pb)
                bnds = [i for i, v in enumerate(lm) if v > 0]
                keep = max(1, patch_limit - g - MARGIN - 1)
                if len(bnds) > keep:
                    pb = pb[bnds[len(bnds) - keep]:]
                    p = bytes(x for x in pb if x < 256).decode("utf-8", errors="ignore")
                    logger.warning("generate_until[inc]: prompt cut to the last %d patches", keep)
                npc = sum(1 for x in pool.get_levels_mask(pb) if x > 0) + 1
            rows.append((p, len(pb) + 1 + g, npc + g + MARGIN))
        out, cur, cb, cp = [], [], 0, 0
        for p, b_cost, p_cost in rows:
            if cur and (cb + b_cost > max_tokens or (patch_limit and cp + p_cost > patch_limit)):
                out.extend(gen.generate(cur)[0])
                cur, cb, cp = [], 0, 0
            cur.append(p)
            cb += b_cost
            cp += p_cost
        if cur:
            out.extend(gen.generate(cur)[0])
        return out

    def _generate_until_online(self, requests, groups, gen_args_by_key) -> List[str]:
        """generate_until for BPEByte models via the backtracking online loop.

        Mirrors spacebyte_feasibility's `_model_generate` override: route generation to the
        bt loop so the patch boundaries match training. Same gen-arg grouping + byte-length
        scaling + stop handling as the stock path; stops are honored inside the loop (early
        exit) and the answer is truncated at the first stop string."""
        from apps.aunet.generate_online import generate_online, generate_lookahead_retok

        # GEN_MODE=lookahead -> P1 lookahead-retokenization decoding (training-consistent
        # as-if-complete masks + rollback) instead of the committed-margin bt loop.
        gen_fn = (generate_lookahead_retok
                  if os.environ.get("GEN_MODE", "").lower() == "lookahead"
                  else generate_online)

        tok = self.generator.tokenizer
        results: List[Optional[str]] = [None] * len(requests)
        for key, items in groups.items():
            ga = gen_args_by_key[key]
            until = ga.get("until", []) or []
            # byte budget: lm-eval counts subword tokens; scale to bytes (~GEN_BYTES_PER_TOKEN
            # per token). No /2 here — generate_online takes bytes directly (no setter x2).
            max_gen_toks = ga.get("max_gen_toks", 256)
            max_gen_len = math.ceil(max_gen_toks * GEN_BYTES_PER_TOKEN)
            temperature = ga.get("temperature", 0.0) or 0.0
            top_k = ga.get("top_k", None)
            greedy = (ga.get("do_sample") is False) or temperature == 0.0

            # Cache-padding fix: setup_prefilling pads EVERY row by generator.max_gen_len at
            # EVERY level (bytes AND patches). The packer below budgets 2*max_gen_len bytes
            # and max_gen_len+PATCH_MARGIN patches per row, but the generator's stale cfg
            # max_gen_len (x2'd by its setter, e.g. 1024) can exceed that budget -> on big
            # chunks padded_lengths.sum() > max_tokens, the deficit-fill turns the last row's
            # padded length NEGATIVE -> "repeats can not be negative" in lengths_to_local_ids.
            # Pin it to this task's byte budget (setter x2 -> lands at <= max_gen_len+1,
            # within both packer reserves).
            self.generator.max_gen_len = max(1, math.ceil(max_gen_len / 2))

            stop_bytes = [tok.encode(s, add_bos=False, add_eos=False) for s in until]
            prompt_bytes = [tok.encode(p, add_bos=False, add_eos=False) for _, p in items]

            # The bt loop RE-PREFILLS the full PACKED batch every step. For a hierarchical byte
            # model there are TWO hard limits, both of which a packed chunk must respect or the
            # pooled attention's index_copy_ goes out of bounds:
            #   * byte encoder seq_len  (encoders[0].max_seqlen, e.g. 8192) -- per single doc,
            #   * patch transformer seq_len (trunk.max_seqlen, e.g. 3200) -- per PACKED chunk
            #     (the chunk's docs pool into one patch sequence).
            # The old packing bounded only BYTES (max_tokens) and ignored the patch limit, so a
            # chunk of several short docs could exceed 3200 patches -> crash. Now: cap each prompt
            # to fit both levels (keep the tail), and pack chunks by BOTH a byte and a patch budget.
            max_tokens = getattr(self.generator, "max_tokens", None) or 16384
            reserve = 2 * max_gen_len                       # worst-case gen BYTES per row
            mdl = getattr(self.generator, "model", None)
            try:
                byte_limit = int(mdl.encoders[0].max_seqlen)
                patch_limit = int(mdl.trunk.max_seqlen)
            except Exception:
                byte_limit, patch_limit = max_tokens, None

            def _levels(pb):
                return self.generator.regex_pool.get_levels_mask(pb) if pb else []

            byte_cap = max(1, min(max_tokens, byte_limit) - reserve - 8)
            prompt_bytes = [pb[-byte_cap:] for pb in prompt_bytes]  # keep tail (stock behaviour)

            # Headroom on the patch budget: generation ALWAYS prepends a BOS patch (levels[0]=1,
            # not counted by the offline _levels(prompt)), and the online streaming boundaries can
            # differ slightly from the offline count used here. Without this margin a maximally-
            # capped prompt hits exactly patch_limit + 1 -> the pool index_copy_ goes OOB (a rare
            # device-side assert deep in the run). Reserve a few patches so it can't reach the cap.
            PATCH_MARGIN = 32
            if patch_limit:
                # A single doc must also fit the patch transformer; truncate by PATCHES (keep the
                # tail). Online boundaries shift when the front is cut, so re-check a few times.
                row_patch_cap = max(1, patch_limit - max_gen_len - PATCH_MARGIN)  # gen + BOS + edge
                capped = []
                for pb in prompt_bytes:
                    for _ in range(4):
                        lm = _levels(pb)
                        if sum(lm) <= row_patch_cap:
                            break
                        bnds = [i for i, l in enumerate(lm) if l >= 1]
                        pb = pb[bnds[len(bnds) - row_patch_cap - 1] + 1:]
                    capped.append(pb)
                prompt_bytes = capped

            patch_counts = [sum(_levels(pb)) for pb in prompt_bytes] if patch_limit else [0] * len(prompt_bytes)
            chunks, cur, cur_b, cur_p = [], [], 0, 0
            for (it, pb), npc in zip(zip(items, prompt_bytes), patch_counts):
                b_cost = len(pb) + reserve
                p_cost = npc + (max_gen_len + PATCH_MARGIN if patch_limit else 0)  # gen + BOS + edge
                if cur and ((cur_b + b_cost > max_tokens) or (patch_limit and cur_p + p_cost > patch_limit)):
                    chunks.append(cur); cur, cur_b, cur_p = [], 0, 0
                cur.append((it, pb)); cur_b += b_cost; cur_p += p_cost
            if cur:
                chunks.append(cur)

            n_trunc = 0
            for chunk in chunks:
                c_items = [c[0] for c in chunk]
                c_prompts = [c[1] for c in chunk]
                out_tokens, _, _ = gen_fn(
                    self.generator, c_prompts, tok.bos_id, max_gen_len,
                    temperature=max(temperature, 1e-6), top_k=top_k, greedy=greedy,
                    stops=stop_bytes, eos=tok.eos_id,
                )
                for (idx, _), toks_row, pb in zip(c_items, out_tokens, c_prompts):
                    gen = toks_row[1 + len(pb):]  # strip BOS + prompt
                    gen = [b for b in gen if 0 <= b < 256]  # drop eos / special ids
                    text = bytes(gen).decode("utf-8", errors="replace")
                    cut = min([text.find(e) for e in until if e and e in text] or [-1])
                    if cut != -1:
                        text = text[:cut]
                    elif until:
                        n_trunc += 1
                    results[idx] = text
            if until and n_trunc:
                logger.warning(
                    f"generate_until[bt]: {n_trunc}/{len(items)} generations hit max_gen_len "
                    f"without a stop (possible truncation; max_gen_toks={max_gen_toks})"
                )
        return results

    def loglikelihood(self, requests: List[Instance]) -> List[Tuple[float, bool]]:
        prompts, continuations = zip(*[req.args for req in requests])
        inputs = [req.args[0] + req.args[1] for req in requests]
        max_gen_len = self.generator.max_gen_len
        # We temporarily lower max gen len
        self.generator.max_gen_len = 1
        # Optional answer-boundary controls, keyed by the exact tokenized input (BOS+bytes) so
        # batching order is irrelevant. _atomic_answer -> answer is one patch; _answer_greedy ->
        # question=bt, answer=greedy (see atomic_answer_loglikelihood / answer_greedy_loglikelihood).
        do_atomic = getattr(self, "_atomic_answer", False)
        do_ansgreedy = getattr(self, "_answer_greedy", False)
        do_offlineq = getattr(self, "_offline_question", False)
        do_greedyq = getattr(self, "_greedy_question", False)
        do_offlinerq = getattr(self, "_offline_root_question", False)
        do_committed = getattr(self, "_committed_answer", False)
        do_rootstats = getattr(self, "_root_stats_answer", False)
        do_cv = getattr(self, "_committed_view", False)
        if do_atomic or do_ansgreedy or do_offlineq or do_greedyq or do_offlinerq or do_committed or do_rootstats or do_cv:
            tok = self.generator.tokenizer
            tail = {}
            cv_tail = {}
            for p, full in zip(prompts, inputs):
                ans_start = len(tok.encode(p, add_bos=True, add_eos=False))   # BOS + prompt bytes
                ft = tuple(tok.encode(full, add_bos=True, add_eos=False))
                tail[ft] = ans_start
                cv_tail[ft] = 1
            if do_atomic:
                self.generator.regex_pool._atomic_tail = tail
            if do_ansgreedy:
                self.generator.regex_pool._answer_greedy_tail = tail
            if do_offlineq:
                self.generator.regex_pool._offline_question_tail = tail
            if do_greedyq:
                self.generator.regex_pool._greedy_question_tail = tail
            if do_offlinerq:
                self.generator.regex_pool._offline_root_question_tail = tail
            if do_committed:
                self.generator.regex_pool._committed_tail = tail
            if do_rootstats:
                self.generator.regex_pool._root_stats_tail = tail
            if do_cv:
                self.generator.regex_pool._committed_view_tail = cv_tail
        _, lls, greedy = self.generator.generate(inputs)
        if do_atomic:
            self.generator.regex_pool._atomic_tail = None
        if do_ansgreedy:
            self.generator.regex_pool._answer_greedy_tail = None
        if do_offlineq:
            self.generator.regex_pool._offline_question_tail = None
        if do_greedyq:
            self.generator.regex_pool._greedy_question_tail = None
        if do_offlinerq:
            self.generator.regex_pool._offline_root_question_tail = None
        if do_committed:
            self.generator.regex_pool._committed_tail = None
        if do_committed:
            self.generator.regex_pool._committed_answer_delta = None
        if do_rootstats:
            self.generator.regex_pool._root_stats_tail = None
        if do_cv:
            self.generator.regex_pool._committed_view_tail = None
            self.generator.regex_pool._committed_view_delta = None
        results = []
        for p, ll, gr in zip(prompts, lls, greedy):
            p_len = len(self.generator.tokenizer.encode(p, add_bos=False, add_eos=False))
            results.append((ll[p_len:].sum().item(), gr[p_len:].all().item()))

        self.generator.max_gen_len = max_gen_len
        return results

    def loglikelihood_rolling(self, requests: List[Instance]) -> List[float]:
        prompts = [req.args[0] for req in requests]
        max_gen_len = self.generator.max_gen_len
        # We temporarily lower max gen len
        self.generator.max_gen_len = 1
        _, lls, _ = self.generator.generate(prompts)
        results = []
        for ll in lls:
            results.append((ll.sum().item(),))
        self.generator.max_gen_len = max_gen_len

        return results
    

def eval_on_val(generator, val_args: ValidationArgs, train_cfg):
    srcs = {}
    for src in val_args.sources:
        path = os.path.join(val_args.root_dir, src)
        srcs[path] = 1.0
    if val_args.use_val_from_train_src:  # only add train sources when requested (they need *.val.jsonl)
        for src in train_cfg.data.sources:
            path = os.path.join(train_cfg.data.root_dir, src)
            srcs[path] = 1.0

    multi_state = init_choice_state("", srcs, 0, get_global_rank(), get_world_size(), "*.val.jsonl")
    path_to_iter = setup_sources(multi_state)

    max_gen_len = generator.max_gen_len
    # We temporarily lower max gen len
    generator.max_gen_len = 1

    all_val_metrics = {}
    for src in path_to_iter:
        jsonl_iterator = path_to_iter[src]
        texts = []
        logger.info(f"Running validation on {src}...")
        for step, (content, state) in enumerate(jsonl_iterator):
            if state['current_iter'] > 0 or (val_args.max_steps is not None and step >= val_args.max_steps):
                break
            content_key = "text" if ("text" in content) else "content"
            texts.append(content[content_key])
        
        _, loglikelihood, _ = generator.generate(texts)

        metrics = defaultdict(list)
        for i, ll in enumerate(loglikelihood):
            tmp = ll.sum().item()
            metrics['nll'].append(tmp)
            metrics['nll_per_token'].append(tmp / len(ll))
            metrics['nll_per_char'].append(tmp / len(texts[i]))
            metrics['nll_per_byte'].append(tmp / len(texts[i].encode('utf-8')))

            metrics['avg_seqlen'].append(len(ll))
        
        for m in metrics:
            metrics[m] = sum(metrics[m]) / len(metrics[m])
        metrics.update(dist_mean_dict(metrics))
        logger.info(f"Validation on {src} done. Metrics: {metrics}")

        name = os.path.basename(src)
        if name in all_val_metrics:
            logger.warning(f"Duplicate source name {name}, path {src} in validation sources, renaming to {name}_1")
            name = f"{name}_1"
        all_val_metrics[name] = metrics

    generator.max_gen_len = max_gen_len

    return all_val_metrics

def launch_eval(cfg: EvalArgs):
    if not torch.distributed.is_initialized():
        setup_torch_distributed(DistributedArgs())
    if (
        Path(cfg.ckpt_dir).exists()
        and (Path(cfg.ckpt_dir) / "params.json").exists()
        and next(Path(cfg.ckpt_dir).glob("*.pth"), None) is not None
    ):
        consolidate_path = Path(cfg.ckpt_dir)
    else:
        consolidate_path = Path(cfg.ckpt_dir) / CONSOLIDATE_FOLDER
        if not consolidate_path.exists() and get_global_rank() == 0:
            consolidate_path = consolidate_checkpoints(cfg.ckpt_dir)

    Path(cfg.dump_dir).mkdir(parents=True, exist_ok=True)
    dump_config(cfg, Path(cfg.dump_dir) / "config.yaml", log_config=False)

    consolidate_path = str(consolidate_path)
    torch.distributed.barrier()
    logger.info("Loading model")
    model, tokenizer, regex_pool, train_cfg = load_consolidated_model_and_tokenizer(
        consolidate_path,
        model_cls=HierarchicalTransformer,
        model_args_cls=HierarchicalArgs,
        # Portability: resolve the patch-tokenizer before the RegexPool is built (the baked path is
        # the training host's). Honors cfg.regex_bpe_tokenizer_path / env TOKENIZER_PATH / relative
        # fallback, so a checkpoint copied to another host evals without editing params.json.
        regex_bpe_tokenizer_path=cfg.regex_bpe_tokenizer_path,
        regex_bpe_tokenizer_kind=cfg.regex_bpe_tokenizer_kind,
    )
    logger.info("Model loaded")
    model.eval()

    # Language-adaptive patching: rebuild the patch-boundary pool with a different tokenizer
    # (e.g. another language's) while keeping the trained byte model + strategy. The model still consumes
    # raw bytes; only WHERE it pools changes.
    if cfg.regex_bpe_tokenizer_path:
        from apps.aunet.data.regex_cutting import RegexPool, RegexArgs
        try:
            strat = OmegaConf.to_container(train_cfg.data.regex.strategy, resolve=True)
        except Exception:
            strat = {"bpe_br": "1@1"}
        regex_pool = RegexPool(RegexArgs(
            strategy=strat,
            bpe_tokenizer_path=cfg.regex_bpe_tokenizer_path,
            bpe_tokenizer_kind=cfg.regex_bpe_tokenizer_kind,
        ))
        logger.info(f"Overrode BPEByte patch tokenizer -> {cfg.regex_bpe_tokenizer_path} "
                    f"(kind={cfg.regex_bpe_tokenizer_kind})")

    # (1b) Strategy override: re-pool the SAME trained byte model with a different boundary rule
    # (e.g. char1 = per-codepoint ~3 B/patch, word1 = regex-cutting ~15 B/patch on CJK). Used for the
    # AU-Net word-vs-char boundary-swap ablation on a single checkpoint.
    if getattr(cfg, "regex_strategy_override", None):
        from apps.aunet.data.regex_cutting import RegexPool, RegexArgs
        regex_pool = RegexPool(RegexArgs(strategy={cfg.regex_strategy_override: "1@1"}))
        logger.info(f"Overrode patch STRATEGY -> {cfg.regex_strategy_override}")

    # (2) Force CAUSAL boundaries for leak-free MC scoring: rebuild the pool with the model's own
    # tokenizer/strategy but online=True + the requested mode (e.g. "greedy" = no-backtracking).
    if cfg.force_bpe_online_mode:
        from apps.aunet.data.regex_cutting import RegexPool, RegexArgs
        rcfg = train_cfg.data.regex
        try:
            strat = OmegaConf.to_container(rcfg.strategy, resolve=True)
        except Exception:
            strat = {"bpe_br": "1@1"}
        tok_path = cfg.regex_bpe_tokenizer_path or getattr(rcfg, "bpe_tokenizer_path", None)
        regex_pool = RegexPool(RegexArgs(
            strategy=strat,
            bpe_tokenizer_path=tok_path,
            bpe_tokenizer_kind=cfg.regex_bpe_tokenizer_kind or getattr(rcfg, "bpe_tokenizer_kind", None),
            bpe_online=True,
            bpe_online_mode=cfg.force_bpe_online_mode,
            bpe_online_placement=getattr(rcfg, "bpe_online_placement", "before_root"),
            bpe_augment_tokenizer_path=cfg.regex_bpe_augment_tokenizer_path,
            bpe_augment_unicode_range=cfg.regex_bpe_augment_unicode_range,
            bpe_distill_path=cfg.force_bpe_distill_path or getattr(rcfg, "bpe_distill_path", None),
            bpe_prefix_free_vocab_path=(cfg.force_bpe_prefix_free_vocab_path
                                        or getattr(rcfg, "bpe_prefix_free_vocab_path", None)),
        ))
        logger.info(f"FORCED causal boundary mode -> online=True mode={cfg.force_bpe_online_mode} "
                    f"(leak-free re-scoring)")

    if cfg.force_online_mode_inplace:
        if getattr(regex_pool, "bpe_online", False):
            regex_pool.bpe_online_mode = cfg.force_online_mode_inplace
            logger.info(f"in-place online boundary mode -> {cfg.force_online_mode_inplace} "
                        f"(no pool rebuild; same trie)")
        else:
            logger.info(f"force_online_mode_inplace={cfg.force_online_mode_inplace} ignored "
                        f"(offline/real-BPE model has no byte-trie mode)")

    if cfg.root_stats_answer_loglikelihood:
        import json as _json
        assert cfg.root_stats_path, "root_stats_answer_loglikelihood needs root_stats_path"
        with open(cfg.root_stats_path) as f:
            blob = _json.load(f)
        # hex token -> P(commit|node) = commit / visit
        regex_pool._root_stats = {bytes.fromhex(k): (c / v if v else 0.0) for k, (c, v) in blob["stats"].items()}
        # optional context-conditioned table: hex(prev_byte||token) -> P(commit | prev, node)
        craw = blob.get("ctx_stats")
        regex_pool._root_stats_ctx = ({bytes.fromhex(k): (c / v if v else 0.0) for k, (c, v) in craw.items()}
                                      if craw else None)
        regex_pool._root_stats_threshold = cfg.root_stats_threshold
        logger.info(f"root_stats loaded: {len(regex_pool._root_stats)} nodes, "
                    f"ctx={len(regex_pool._root_stats_ctx) if regex_pool._root_stats_ctx else 0}, "
                    f"threshold={cfg.root_stats_threshold}")

    generator = PackedHierarchicalCausalTransformerGenerator(cfg.generator, model, tokenizer, regex_pool)

    wrap = EvalHarnessLM(generator)
    wrap._atomic_answer = cfg.atomic_answer_loglikelihood
    wrap._answer_greedy = cfg.answer_greedy_loglikelihood
    wrap._offline_question = cfg.offline_question_loglikelihood
    wrap._greedy_question = cfg.greedy_question_loglikelihood
    wrap._offline_root_question = cfg.offline_root_question_loglikelihood
    wrap._committed_answer = cfg.committed_answer_loglikelihood
    assert not cfg.bt_committed_answer_loglikelihood, (
        "bt_committed_answer_loglikelihood was removed on 2026-10-05; the field remains only so "
        "archived configs load. Use committed_answer_loglikelihood or root_stats_answer_loglikelihood."
    )
    wrap._root_stats_answer = cfg.root_stats_answer_loglikelihood
    wrap._committed_view = cfg.committed_view_loglikelihood
    # Expand the BLT-style noisy-HellaSwag suite (sentinel "hellaswag_noise")
    # into its 15 ConfigurableTask variants before evaluation. No-op otherwise.
    harness_kwargs = asdict(cfg.harness)
    harness_kwargs["tasks"] = expand_noise_tasks(
        harness_kwargs.get("tasks"), base_seed=cfg.harness.numpy_random_seed
    )
    # Expand the realistic-typo noisy-QUESTION HellaSwag suite (sentinel
    # "hellaswag_typo") into its 8 ConfigurableTask variants. Also clones stock
    # hellaswag (no include_path), so it sits beside expand_noise_tasks. No-op otherwise.
    harness_kwargs["tasks"] = expand_typo_tasks(
        harness_kwargs.get("tasks"), base_seed=cfg.harness.numpy_random_seed
    )
    # Expand typo sentinels for OTHER downstream tasks (boolq_typo / piqa_typo /
    # arc_easy_typo / arc_challenge_typo) into their 8 variants each. No-op otherwise.
    harness_kwargs["tasks"] = expand_typo_ds_tasks(
        harness_kwargs.get("tasks"), base_seed=cfg.harness.numpy_random_seed
    )
    # Expand the CMUdict G2P proxy sentinel ("phonology_g2p"). No-op otherwise.
    harness_kwargs["tasks"] = expand_g2p_tasks(harness_kwargs.get("tasks"))
    # Register custom task YAMLs (FLORES-200, gen-mc) via a TaskManager(include_path=...).
    include_path = harness_kwargs.pop("include_path", None)
    # Expand the generation-framed noisy-HellaSwag suite (sentinel "hellaswag_noise_gen").
    # Done AFTER popping include_path because it must load the custom hellaswag_gen base
    # task to clone. No-op when the sentinel is absent.
    harness_kwargs["tasks"] = expand_noise_tasks_gen(
        harness_kwargs.get("tasks"),
        base_seed=cfg.harness.numpy_random_seed,
        include_path=include_path,
    )
    # Expand the CUTE suite (sentinel "cute") into its 14 cute_<split> task names.
    # These are plain YAML tasks in the gen-mc include_path, so the TaskManager
    # below resolves them; only the aggregate rows need post-processing.
    harness_kwargs["tasks"] = expand_cute_tasks(harness_kwargs.get("tasks"))
    # Prompt Boundary Problem (cut-point BPC): pop the "pbp" sentinel; it is scored directly
    # through wrap.loglikelihood (not an lm-eval task). Run on ALL ranks with identical inputs
    # (matches the simple_evaluate collective pattern); only rank 0 merges/writes the rows.
    harness_kwargs["tasks"], run_pbp_flag = pop_pbp_sentinel(harness_kwargs.get("tasks"))
    harness_kwargs["tasks"], run_pbp_mc_flag = pop_pbp_mc_sentinel(harness_kwargs.get("tasks"))
    harness_kwargs["tasks"], run_despace_mc_flag = pop_despace_mc_sentinel(harness_kwargs.get("tasks"))
    harness_kwargs["tasks"], run_brittle_mc_flag = pop_brittle_mc_sentinel(harness_kwargs.get("tasks"))
    task_manager = TaskManager(include_path=include_path) if include_path else None
    if harness_kwargs["tasks"]:
        results = simple_evaluate(model=wrap, task_manager=task_manager, **harness_kwargs)
    else:
        results = {"results": {}}  # pbp-only run: no lm-eval tasks to evaluate
    # harness.limit takes PRIORITY over the pre-cached PBP corpus: when set, cap the directly-scored
    # PBP / PBP-MC suites too (else a `limit=5` debug run still scores the full cached corpus).
    _pbp_limit = cfg.harness.limit if cfg.harness is not None else None
    pbp_results = run_pbp(wrap.loglikelihood, load_items(cfg.pbp_items_path), limit=_pbp_limit) if run_pbp_flag else None
    pbp_mc_results = run_pbp_mc(wrap.loglikelihood, limit=_pbp_limit) if run_pbp_mc_flag else None
    despace_mc_results = run_despace_mc(wrap.loglikelihood, limit=_pbp_limit) if run_despace_mc_flag else None
    brittle_mc_results = run_brittle_mc(wrap.loglikelihood, limit=_pbp_limit) if run_brittle_mc_flag else None
    # Inject BLT Table 3 aggregates (loglikelihood acc_norm suite + generation exact_match suite).
    if get_global_rank() == 0 and isinstance(results, dict) and "results" in results:
        results["results"].update(summarize_noise(results["results"]))
        results["results"].update(summarize_noise_gen(results["results"]))
        results["results"].update(summarize_cute(results["results"]))
        results["results"].update(summarize_typo(results["results"]))
        results["results"].update(summarize_typo_ds(results["results"]))
        if pbp_results:
            results["results"].update(pbp_results)
        if pbp_mc_results:
            results["results"].update(pbp_mc_results)
        if despace_mc_results:
            results["results"].update(despace_mc_results)
        if brittle_mc_results:
            results["results"].update(brittle_mc_results)
    val_results =  None
    if cfg.validation:
        val_results = eval_on_val(generator, cfg.validation, train_cfg)
    if get_global_rank() == 0:
        # Pin the headline number to its checkpoint + segmentation scheme. Without this, the
        # dumped config.model_args is null and a result row can't be traced to a ckpt/segmenter.
        # ADD-ONLY: extra key on the results dict (+ a standalone sidecar) so ablation_results.py
        # (which only reads results["results"]/results["config"]) is unaffected.
        rp = getattr(generator, "regex_pool", None)
        try:
            _mdl_cfg = getattr(train_cfg, "model", None)
            _dims = getattr(_mdl_cfg, "dimensions", None) if _mdl_cfg is not None else None
            _lyrs = getattr(_mdl_cfg, "layers", None) if _mdl_cfg is not None else None
        except Exception:
            _dims = _lyrs = None
        eval_meta = {
            "ckpt_dir": cfg.ckpt_dir,
            "consolidate_path": consolidate_path,
            "eval_name": cfg.name,
            "bpe_online": bool(getattr(rp, "bpe_online", False)),
            "bpe_online_mode": getattr(rp, "bpe_online_mode", None),
            "bpe_online_placement": getattr(rp, "bpe_online_placement", None),
            "bpe_context_prefix": getattr(rp, "bpe_context_prefix", None),
            "bpe_online_committed_view": getattr(rp, "bpe_online_committed_view", None),
            "model_dim": getattr(model, "dim", None),
            "model_n_layers": getattr(model, "n_layers", None),
            "model_dimensions": list(_dims) if _dims is not None else None,
            "model_layers": list(_lyrs) if _lyrs is not None else None,
        }
        if isinstance(results, dict):
            results["eval_meta"] = eval_meta
        with open(Path(cfg.dump_dir) / "results.json", "w") as f:
            f.write(json.dumps(results, default=handle_non_serializable))
        with open(Path(cfg.dump_dir) / "eval_meta.json", "w") as f:
            f.write(json.dumps(eval_meta, default=handle_non_serializable))
        logger.info(f"Eval metadata: {eval_meta}")
        logger.info(f"All evaluation results: {results['results']}")
        if val_results is not None:
            with open(Path(cfg.dump_dir) / "validation.json", "w") as f:
                f.write(json.dumps(val_results, default=handle_non_serializable))
            logger.info(f"All validation results: {val_results}")
    if cfg.metric_log_dir and get_global_rank() == 0:
        metric_log_path = Path(cfg.metric_log_dir) / "metrics.eval.jsonl"

        logger.info(f"Writing metric logs to {metric_log_path}")
        timestamp = {
            "created_at": datetime.utcnow().isoformat(),
        }
        if cfg.global_step is not None:
            timestamp["global_step"] = cfg.global_step
        print(
            json.dumps(timestamp | results["results"]),
            file=open(metric_log_path, mode="a"),
            flush=True,
        )

        val_log_path = Path(cfg.metric_log_dir) / "metrics.validation.jsonl"
        if val_results is not None:
            print(
                json.dumps(timestamp | val_results),
                file=open(val_log_path, mode="a"),
                flush=True,
            )
    
    del generator


def main():
    """
    The command line interface here uses OmegaConf https://omegaconf.readthedocs.io/en/2.3_branch/usage.html#from-command-line-arguments
    This accepts arguments as a dot list
    So if the dataclass looks like

    @dataclass
    class DummyArgs:
        name: str
        model: HierarchicalArgs

    @dataclass
    class HierarchicalArgs:
        dim: int

    Then you can pass model.dim=32 to change values in HierarchicalArgs
    or just name=tictac for top level attributes.

    The behavior here is as follows:
    1. We instantiate EvalArgs with its default values
    2. We override those default values with the ones in the provided config file
    3. We override the result with the additional arguments provided through command line

    For example, if the config is the following

    model:
        dim: 128
        n_layers: 4

    and you call eval.py with eval.py model.dim=64

    Then the final TrainArgs will have

    model:
        dim: 64
        n_layers: 4

    Plus all the default values in EvalArgs dataclass.
    """
    cli_args = OmegaConf.from_cli()
    file_cfg = OmegaConf.load(cli_args.config)
    # We remove 'config' attribute from config as the underlying DataClass does not have it
    del cli_args.config

    default_cfg = OmegaConf.structured(EvalArgs())
    cfg = OmegaConf.merge(default_cfg, file_cfg, cli_args)
    cfg = OmegaConf.to_object(cfg)
    launch_eval(cfg)


if __name__ == "__main__":
    main()
