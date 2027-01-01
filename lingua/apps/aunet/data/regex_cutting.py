import logging
from pathlib import Path
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Dict, List, Optional
from collections import deque
import numpy as np
import regex as re

logger = logging.getLogger(__name__)

@lru_cache(maxsize=256)
def utf8_byte_length(c):
    # Precompute byte lengths for quick lookup
    codepoint = ord(c)
    if codepoint <= 0x7F:
        return 1
    elif codepoint <= 0x7FF:
        return 2
    elif codepoint <= 0xFFFF:
        return 3
    else:
        return 4

def get_utf8_byte_length(first_byte_int):
    # Check the number of leading 1 bits in the integer representation
    if first_byte_int & 0b10000000 == 0:
        return 1  # 1-byte character (0xxxxxxx)
    elif first_byte_int & 0b11100000 == 0b11000000:
        return 2  # 2-byte character (110xxxxx)
    elif first_byte_int & 0b11110000 == 0b11100000:
        return 3  # 3-byte character (1110xxxx)
    elif first_byte_int & 0b11111000 == 0b11110000:
        return 4  # 4-byte character (11110xxx)
    else:
        return 0  # Invalid UTF-8 leading byte

def shrink_to_valid_bytes(byte_tokens: List[int]):
        def where_to_cut(_byte_tokens, end: bool):
            cut_idx = 0
            if end:
                _byte_tokens = _byte_tokens[:-5:-1]
            else:
                _byte_tokens = _byte_tokens[:5]

            for b in _byte_tokens:
                if not (b >= 128 and b < 192):
                    break
                cut_idx += 1

            # Robustness: with arbitrary / sampled bytes (e.g. top_p decoding), a window edge
            # can be empty or made entirely of UTF-8 continuation bytes, so there is no
            # complete leading/trailing char to align to. Trim exactly those bytes instead of
            # indexing out of range (the original `_byte_tokens[cut_idx]` raised IndexError).
            if cut_idx >= len(_byte_tokens):
                if cut_idx == 0:
                    return None
                return -cut_idx if end else cut_idx

            num_expected_bytes = get_utf8_byte_length(_byte_tokens[cut_idx] if end else _byte_tokens[0])
            if num_expected_bytes == cut_idx + 1:
                cut_idx = None
            elif end:
                cut_idx = - (cut_idx + 1)

            return cut_idx
        
        start, end = where_to_cut(byte_tokens, False), where_to_cut(byte_tokens, True)
        return byte_tokens[start:end], start, end
        

def map_codepoint_to_byte(text):
    """Return the offset after the character like nb byte for this character"""
    length = len(text)

    mapping = np.zeros(length, dtype=np.int32)
    byte_offset = -1

    for char_offset, char in enumerate(text):
        byte_length = utf8_byte_length(char)
        byte_offset += byte_length
        mapping[char_offset] = byte_offset

    return mapping

WORD_PUNCT_RE = (r'( ?\p{L}{1,16})|\p{N}{1,3}| ?([^\s\p{L}\p{N}]){1,3}+[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+', None)
NWORD_PUNCT_RE = (r'\p{{N}}{{1,3}}|(?:[^\s\p{{L}}\p{{N}}]{{1,3}}[\r\n]*)|\s*[\r\n]', r'(\S+?\s){{{gs}}}')
PUNCT_RE = (r'\d{1,3}(?=(\d{3})+(?!\d))|\d{1,3}(?=\D|$)|([^\s\p{L}\p{N}]){1,3}+[\r\n]*|\s*[\r\n]', None)

@dataclass
class RegexArgs:
    strategy: Dict[str, str] = field(default_factory=dict)
    # Path to the tokenizer whose token boundaries define patch boundaries for any `bpe*`
    # strategy (the "BPEByte" patching). Default is a llama3-style tiktoken tokenizer.model.
    bpe_tokenizer_path: Optional[str] = None
    # Patch tokenizer kind: "tiktoken" (.model) or "hf" (HuggingFace tokenizer.json, e.g. Qwen2
    # tokenizer.json for the patch-tokenizer-swap eval). None -> auto-detect
    # from the path (.json or a directory -> hf, else tiktoken).
    bpe_tokenizer_kind: Optional[str] = None
    # SURGICAL vocab AUGMENT (not swap): ADD a second tokenizer's tokens on top of the primary
    # trie, optionally filtered to a unicode range "LO-HI" (hex, e.g. "0C00-0C7F" = Telugu). Lets
    # e.g. English keep llama3 boundaries while Telugu gets BLOOM word-patches, not byte-fallback.
    bpe_augment_tokenizer_path: Optional[str] = None
    bpe_augment_unicode_range: Optional[str] = None
    # ONLINE tokenization (port of spacebyte's `--bpe_online`): compute training patch
    # boundaries with the CAUSAL byte-trie tokenizer (the same one generation uses) instead of
    # offline real-BPE, so the model trains the way it decodes (no future-boundary leak).
    bpe_online: bool = False
    # Byte-trie mode: "bt" (longest-match + backtracking; matches spacebyte's `root:bt`/br_bt) or
    # "greedy" (dead-end commit, no backtrack, O(n) generation). Only used when bpe_online.
    bpe_online_mode: str = "bt"
    # Offline-tokenized "context prefix" (bytes): the first N bytes of each sequence get OFFLINE
    # real-BPE boundaries (a pre-tokenized context), the rest get online boundaries. 0 = fully
    # online (spacebyte's main 760M run). 2048 = optional prefix run. Only used when bpe_online.
    bpe_context_prefix: int = 0
    # Patch-boundary PLACEMENT relative to each trie token (online only). "before_root" (default,
    # current) puts the boundary on the token's LAST byte (index e-1, matching AU-Net's bpe_br);
    # "root" puts it at the next-token START (index e, like spacebyte's "root"). Must be identical
    # at train AND generation or the model decodes on boundaries it never trained on.
    bpe_online_placement: str = "before_root"
    # Exact delayed-mask training (the "full fix"): emit the per-byte committed-patch index from
    # the streaming ByteTrieIncrementalParser as a 3rd data view, used as repeat_idx in up()'s
    # teacher-forced branch so training conditions on the SAME margin-delayed committed context
    # the decoder has (train/gen gap = 0). False -> 2-row data, bit-identical to before. Only used
    # when bpe_online; requires bpe_context_prefix == 0. See Delayed_mask_training.md.
    bpe_online_committed_view: bool = False
    # Hybrid prefill/decode tokenization (PoC/hybrid_prefill_decode_tokenization_en.md): each
    # document is split at a per-doc byte boundary P into a PREFILL region [0,P) parsed NON-causally
    # (offline real-BPE or longest-match-bt) and a DECODE region [P,n) parsed causally with
    # root_greedy. The hybrid objective lives entirely in the per-byte level_mask; region membership
    # is recomputed deterministically at eval (content-hash boundary). Only used when bpe_hybrid.
    # Requires the decode regime: bpe_online=true, bpe_online_mode=greedy, bpe_online_placement=root.
    bpe_hybrid: bool = False
    bpe_hybrid_prefill: str = "offline_leaf"   # prefill: "offline_leaf" (offline-BPE, before_root) | "offline_root" (offline-BPE, ROOT) | "bt"
    bpe_hybrid_boundary: str = "uniform_full"  # boundary sampler: "uniform_full" B1 | "static_half" B2 | "uniform_mid" B3
    bpe_hybrid_seed: int = 0                    # mixed with md5(text) -> deterministic per-doc boundary
    track_decode_bpb: bool = False              # opt-in: emit per-byte decode-region mask as a 3rd data
    # row so train.py logs the leak-free decode-part BPB (bpb/decode). Hybrid-only; default off keeps
    # the data pipeline and loss byte-identical.
    # V5 ablation (S1): bpe_online_mode="distilled" — causal k-gram-backoff classifier distilled
    # from offline real-BPE cuts (apps/aunet/data/boundary_distill.py). Path to the .npz tables.
    bpe_distill_path: Optional[str] = None
    # V6 ablation (S3): bpe_online_mode="prefix_free" — first-match walk over a prefix-free
    # pruned vocab (no kept token is a prefix of another). Path to the hex-lines vocab file.
    bpe_prefix_free_vocab_path: Optional[str] = None
    # Statistic-based causal boundaries: bpe_online_mode="root_stats" commits at each is_token node
    # when P(commit|node) >= threshold (causal, no next-byte lookahead). Path to the json table from
    # apps.aunet.data.bpe_root_stats; threshold for the commit decision. Leak-free TRAINING boundaries.
    bpe_root_stats_path: Optional[str] = None
    bpe_root_stats_threshold: float = 0.5
    # Entropy patching (BLT, arXiv:2412.09871): bpe_online_mode="entropy" derives patch boundaries
    # from a small causal byte-LM's next-byte entropy H(x_t) instead of a BPE trie. Leak-free/causal
    # like root_greedy and placement is forced to "root" (patch start). Needs NO bpe_tokenizer.
    # See apps/aunet/data/entropy_patch.py and plan_entropy_patching.md.
    entropy_model_path: Optional[str] = None     # consolidated dir (params.json + consolidated.pth)
    entropy_rule: str = "monotonic"              # "global" (H>theta) or "monotonic" (dH>theta)
    entropy_theta: float = 0.0                    # threshold; calibrate for target bytes/patch
    entropy_newline_reset: bool = False          # reset LM context at '\n' (drift guard, BLT 4.4)
    entropy_gpu: bool = False                      # Option A: skip the CPU entropy model in the data
                                                   # workers; the dataloader emits a placeholder mask and
                                                   # apps/aunet/train.py overrides level_mask with a
                                                   # batched GPU forward (entropy_patch.entropy_level_mask_gpu).
    entropy_precompute_path: Optional[str] = None  # Option B (preferred): sqlite cache of per-document
                                                   # entropy boundaries built offline by
                                                   # apps/aunet/precompute_entropy_boundaries.py. When set,
                                                   # train AND eval read boundaries by content hash (no
                                                   # entropy forward in the loop). Overrides entropy_gpu.

    # Stochastic boundary dropout (BPEByte-Inv). TRAIN-ONLY regularizer that breaks the model's
    # binding to one tokenizer's specific boundary POSITIONS (the failure diagnosed in
    # PoC/tokenizer_swap_all_results.md: a llama3->gemma swap costs -2.3 acc_norm on English even
    # at identical average granularity). Each interior level-1 boundary is dropped with prob
    # `bpe_boundary_dropout`; when `bpe_boundary_dropout_keep_count` the same number of boundaries
    # is re-inserted at uniformly random free positions, so the patch COUNT (and hence the trunk's
    # sequence length / compute) is preserved in expectation and only the positions move.
    # Deterministic per document (md5(text) ^ seed) like _hybrid_sample_boundary, so resume is exact
    # and no dataloader RNG state has to be checkpointed. Applied in online_levels_mask (the training
    # data path) and, when `bpe_boundary_dropout_eval`, in _online_levels_mask_bytes (eval/generation)
    # as well; by default eval does NOT jitter, which is the historical behaviour.
    # mode:
    #   "free"        -- drop boundaries and re-insert at uniformly random positions. Patch COUNT is
    #                    preserved exactly (so bytes/patch is unchanged), but the resulting patches
    #                    are arbitrary byte spans: they generally do NOT lie in Prefix(R), the
    #                    vocabulary's prefix closure. Maximum position entropy, zero vocabulary
    #                    grounding.
    #   "prefix_safe" -- re-parse stochastically: walk the trie from each patch start and cut EARLY
    #                    with prob `bpe_boundary_dropout` instead of running to the dead-end. Every
    #                    patch stays a valid trie path (in Prefix(R)) because a prefix of a trie path
    #                    is a trie path. Note this can only SHORTEN patches -- lengthening would have
    #                    to cross a dead-end, which by definition leaves Prefix(R) -- so bytes/patch
    #                    drops and the trunk sees more positions. Pick q accordingly.
    #   "token_safe"  -- as prefix_safe, but cuts are allowed only at `is_token` nodes, so every
    #                    patch is a COMPLETE vocabulary entry rather than merely a prefix of one.
    bpe_boundary_dropout: float = 0.0
    bpe_boundary_dropout_mode: str = "free"
    bpe_boundary_dropout_keep_count: bool = True
    bpe_boundary_dropout_seed: int = 0
    # Apply the SAME jitter on the eval/generation path. Default False keeps the historical
    # behaviour (train-only jitter), which is a regulariser but confounds any measurement of
    # "what does the vocabulary prior buy": the model then trains on jittered boundaries and is
    # scored on real BPE ones, so a BPB gap mixes lost prior with train/eval mismatch. Set True to
    # measure the prior itself -- both paths then use the same rule, and because the jitter is
    # deterministic in md5(text) a document gets the identical boundaries in training and at eval.
    bpe_boundary_dropout_eval: bool = False

# Patch-boundary placement -> byte offset subtracted from the token's end-exclusive index `e`.
#   before_root (off 1)  -> e-1, the token's LAST byte
#   root        (off 0)  -> e,   the NEXT token's first byte (patch start)
#   root1       (off -1) -> e+1, one byte PAST the patch start
#   root2       (off -2) -> e+2, two bytes past it
# rootN delays every boundary by N bytes relative to root. Delaying stays causal (a boundary only
# ever moves later, never earlier), so it cannot leak future bytes into the encoder's pooling.
# The cost is at the sequence tail: min(e+N, n-1) clamps, so up to N boundaries can collapse onto
# n-1 and be lost from the mask (it is built as a set). Measured on 8192-byte sequences that is
# 0.02% of boundaries for root1 — negligible, but it grows with N.
_PLACEMENT_OFF = {"before_root": 1, "root": 0, "root1": -1, "root2": -2}


def _placement_off(placement: str) -> int:
    try:
        return _PLACEMENT_OFF[placement]
    except KeyError:
        raise ValueError(f"unknown bpe_online_placement {placement!r}; "
                         f"have {sorted(_PLACEMENT_OFF)}")


class RegexPool:
    def __init__(self, args: RegexArgs):
        self.patterns: List[re.Pattern] = []
        self.strategy = args.strategy
        self.bpe_tokenizer = None
        # Online-tokenization settings (see RegexArgs); _byte_trie is built lazily.
        self.bpe_online = getattr(args, "bpe_online", False)
        self.bpe_online_mode = getattr(args, "bpe_online_mode", "bt")
        self.bpe_context_prefix = getattr(args, "bpe_context_prefix", 0)
        self.bpe_online_placement = getattr(args, "bpe_online_placement", "before_root")
        self.bpe_online_committed_view = getattr(args, "bpe_online_committed_view", False)
        self.bpe_distill_path = getattr(args, "bpe_distill_path", None)
        self.bpe_prefix_free_vocab_path = getattr(args, "bpe_prefix_free_vocab_path", None)
        self.bpe_augment_tokenizer_path = getattr(args, "bpe_augment_tokenizer_path", None)
        self.bpe_augment_unicode_range = getattr(args, "bpe_augment_unicode_range", None)
        # Entropy patching (bpe_online_mode == "entropy"): a causal byte-LM scores patch boundaries.
        self.entropy_model_path = getattr(args, "entropy_model_path", None)
        self.entropy_rule = getattr(args, "entropy_rule", "monotonic")
        self.entropy_theta = getattr(args, "entropy_theta", 0.0)
        self.entropy_newline_reset = getattr(args, "entropy_newline_reset", False)
        self.entropy_gpu = getattr(args, "entropy_gpu", False)
        self.entropy_precompute_path = getattr(args, "entropy_precompute_path", None)
        # Hybrid prefill/decode tokenization (see RegexArgs).
        self.bpe_hybrid = getattr(args, "bpe_hybrid", False)
        self.bpe_hybrid_prefill = getattr(args, "bpe_hybrid_prefill", "offline_leaf")
        self.bpe_hybrid_boundary = getattr(args, "bpe_hybrid_boundary", "uniform_full")
        self.bpe_hybrid_seed = getattr(args, "bpe_hybrid_seed", 0)
        # Train-only boundary jitter (see RegexArgs).
        self.bpe_boundary_dropout = float(getattr(args, "bpe_boundary_dropout", 0.0) or 0.0)
        self.bpe_boundary_dropout_mode = getattr(args, "bpe_boundary_dropout_mode", "free") or "free"
        self.bpe_boundary_dropout_keep_count = getattr(args, "bpe_boundary_dropout_keep_count", True)
        self.bpe_boundary_dropout_seed = getattr(args, "bpe_boundary_dropout_seed", 0)
        self.bpe_boundary_dropout_eval = bool(getattr(args, "bpe_boundary_dropout_eval", False))
        self._entropy_patcher = None
        self._entropy_em_gpu_obj = None  # lazy GPU entropy model for the eval/prefill boundary path
        self._entropy_pre_db = None      # lazy sqlite handle (reopened per-process for fork safety)
        self._entropy_pre_pid = None
        self._entropy_pre_miss = 0       # count of precompute cache misses (should stay ~0)
        # --- segmentation cache: memoize get_levels_mask (the CPU bottleneck of byte-model
        # loglikelihood eval) per (scheme, mode, byte-sequence). Disk-backed when env
        # REGEX_SEG_CACHE=<path.pkl> is set: load on init, atexit-save if dirty. Boundaries are
        # deterministic given (scheme, mode, bytes), so this is a pure memo -> exact reproducibility.
        import os as _os, hashlib as _hl, atexit as _atexit, pickle as _pk, tempfile as _tf
        # Entropy boundaries depend on the byte-LM WEIGHTS, not just the path: fold a content hash of
        # consolidated.pth into the sig so retraining/recalibrating to the same path never serves stale
        # cached boundaries (silent train/eval contamination -- review #7). Cheap: size+mtime of the
        # weight file (md5 of ~90MB on every RegexPool build would be wasteful and is unnecessary for
        # cache-keying). Falls back to the path string if the file is absent (e.g. config validation).
        self._entropy_weight_sig = None
        if self.bpe_online_mode == "entropy" and self.entropy_model_path:
            try:
                _wf = _os.path.join(self.entropy_model_path, "consolidated.pth")
                _st = _os.stat(_wf)
                self._entropy_weight_sig = (int(_st.st_size), int(_st.st_mtime))
            except OSError:
                self._entropy_weight_sig = ("missing", self.entropy_model_path)
        # EVERY input that can move a boundary must be in this key. The cache is content-addressed
        # on (sig, mode, bytes) alone, so a field omitted here lets two differently-configured runs
        # share entries and silently serve the wrong segmentation -- the same class of bug the
        # entropy weight-hash above guards against (review #7). Most important of these:
        # bpe_tokenizer_path DEFINES the trie, so a tokenizer swap on one checkpoint would
        # otherwise reuse the previous tokenizer's boundaries.
        # The tokenizer/root-stats fields are read off `args`: they are not bound onto self until
        # the strategy loop further down, which runs after this signature is built.
        self._seg_sig = _hl.md5(repr((
            sorted(self.strategy.items()) if hasattr(self.strategy, "items") else self.strategy,
            getattr(args, "bpe_tokenizer_path", None), getattr(args, "bpe_tokenizer_kind", None),
            self.bpe_online, self.bpe_online_mode, self.bpe_online_placement, self.bpe_context_prefix,
            self.bpe_online_committed_view, self.bpe_distill_path, self.bpe_prefix_free_vocab_path,
            self.bpe_augment_tokenizer_path, self.bpe_augment_unicode_range,
            getattr(args, "bpe_root_stats_path", None),
            getattr(args, "bpe_root_stats_threshold", 0.5),
            self.entropy_model_path, self.entropy_rule, self.entropy_theta, self.entropy_newline_reset,
            getattr(args, "entropy_dtype", "fp16"), self.entropy_gpu, self.entropy_precompute_path,
            self._entropy_weight_sig,
            self.bpe_hybrid, self.bpe_hybrid_prefill, self.bpe_hybrid_boundary, self.bpe_hybrid_seed,
        )).encode()).hexdigest()[:12]
        self._seg_cache = None
        self._seg_cache_dirty = False
        self._seg_cache_path = _os.environ.get("REGEX_SEG_CACHE")
        if self._seg_cache_path:
            try:
                with open(self._seg_cache_path, "rb") as _f:
                    self._seg_cache = _pk.load(_f)
            except Exception:
                self._seg_cache = {}
            def _save_seg_cache():
                if not getattr(self, "_seg_cache_dirty", False):
                    return
                d = _os.path.dirname(self._seg_cache_path) or "."
                _os.makedirs(d, exist_ok=True)
                fd, tmp = _tf.mkstemp(dir=d)
                with _os.fdopen(fd, "wb") as _g:
                    _pk.dump(self._seg_cache, _g)
                _os.replace(tmp, self._seg_cache_path)
            _atexit.register(_save_seg_cache)
            logger.info(f"seg-cache: {len(self._seg_cache)} entries from {self._seg_cache_path} (sig {self._seg_sig})")
        self._byte_trie = None
        self._byte_trie_base = None      # pre-augment copy; see byte_trie / assert_augment_isolation
        self._distill_pred = None
        # Statistic-based causal boundaries (root_stats mode): load P(commit|node) tables if a path
        # is given, so the TRAINING data pipeline can place leak-free boundaries causally.
        self.bpe_root_stats_path = getattr(args, "bpe_root_stats_path", None)
        self._root_stats_threshold = getattr(args, "bpe_root_stats_threshold", 0.5)
        self._root_stats = None
        self._root_stats_ctx = None
        if self.bpe_root_stats_path:
            import json as _json
            with open(self.bpe_root_stats_path) as f:
                _blob = _json.load(f)
            self._root_stats = {bytes.fromhex(k): (c / v if v else 0.0) for k, (c, v) in _blob["stats"].items()}
            _craw = _blob.get("ctx_stats")
            self._root_stats_ctx = ({bytes.fromhex(k): (c / v if v else 0.0) for k, (c, v) in _craw.items()}
                                    if _craw else None)
            logger.info(f"root_stats loaded for training: {len(self._root_stats)} nodes, "
                        f"ctx={len(self._root_stats_ctx) if self._root_stats_ctx else 0}, "
                        f"threshold={self._root_stats_threshold}")
        for i, strategy in enumerate(args.strategy):
            logger.info(f"Strategy {i}: {strategy}")
            if strategy.startswith("word"):
                gs = int(args.strategy[strategy].split('@')[0])
                pat = (re.compile(NWORD_PUNCT_RE[0].format()), re.compile(NWORD_PUNCT_RE[1].format(gs=gs)))
                self.patterns.append(pat)
            elif strategy.startswith("pretok"):
                self.patterns.append((re.compile(WORD_PUNCT_RE[0]), None))
            elif strategy.startswith("punct"):
                self.patterns.append((re.compile(PUNCT_RE[0]), None))
            elif strategy.startswith("bpe"):
                # BPEByte: patch boundaries = end of each BPE token. The tokenizer is usually
                # llama3 tiktoken, but can be any tokenizer exposing get_token_offsets (e.g. an
                # HF tokenizer.json) for the patch-tokenizer-swap eval.
                # Entropy patching needs NO BPE tokenizer (boundaries come from the byte-LM): skip
                # the tokenizer load entirely when online entropy mode is selected.
                if self.bpe_online and self.bpe_online_mode == "entropy":
                    self.patterns.append(("bpe", None))
                    continue
                if self.bpe_tokenizer is None:
                    assert args.bpe_tokenizer_path, (
                        "A 'bpe*' regex strategy requires regex.bpe_tokenizer_path"
                    )
                    kind = getattr(args, "bpe_tokenizer_kind", None)
                    if not kind:
                        p = str(args.bpe_tokenizer_path)
                        kind = "hf" if (p.endswith(".json") or Path(p).is_dir()) else "tiktoken"
                    if kind == "hf":
                        from lingua.tokenizer import HFOffsetTokenizer
                        self.bpe_tokenizer = HFOffsetTokenizer(args.bpe_tokenizer_path)
                    else:
                        from lingua.tokenizer import TikTokenTokenizer
                        self.bpe_tokenizer = TikTokenTokenizer(args.bpe_tokenizer_path)
                    logger.info(f"BPE patch tokenizer loaded ({kind}): {args.bpe_tokenizer_path} "
                                f"(vocab {self.bpe_tokenizer.n_words})")
                self.patterns.append(("bpe", None))
            else:
                raise ValueError(f"Unknown strategy: {strategy}")

    # ------------------------------------------------------------------ #
    # ONLINE (causal byte-trie) patch boundaries — training port of       #
    # spacebyte's `--bpe_online`. See apps/aunet/data/byte_trie.py.        #
    # ------------------------------------------------------------------ #
    @property
    def byte_trie(self):
        if self._byte_trie is None:
            # V6 (prefix_free): the trie holds ONLY the pruned prefix-free vocab (first-match
            # walk + dead-end fallback), not the full tokenizer vocab + 256 singles.
            if self.bpe_online_mode == "prefix_free":
                assert self.bpe_prefix_free_vocab_path, (
                    "bpe_online_mode=prefix_free needs bpe_prefix_free_vocab_path "
                    "(build with: python -m apps.aunet.data.boundary_distill)"
                )
                from apps.aunet.data.byte_trie import build_byte_trie_from_token_bytes
                from apps.aunet.data.boundary_distill import load_prefix_free_vocab
                self._byte_trie = build_byte_trie_from_token_bytes(
                    load_prefix_free_vocab(self.bpe_prefix_free_vocab_path))
            else:
                assert self.bpe_tokenizer is not None, "online boundaries need a bpe* strategy"
                from apps.aunet.data.byte_trie import build_byte_trie_from_tokenizer
                self._byte_trie = build_byte_trie_from_tokenizer(self.bpe_tokenizer)
                aug = getattr(self, "bpe_augment_tokenizer_path", None)
                if aug:
                    # Keep the PRE-augment trie. Grafting is meant to be surgical -- the target
                    # script gains word-level patches, every other script keeps its boundaries --
                    # but that is a claim about trie geometry, not something the caller can see.
                    # Retaining the base trie turns it into a checkable property: parse the same
                    # bytes through both and diff (assert_augment_isolation / byte_trie_base).
                    self._byte_trie_base = build_byte_trie_from_tokenizer(self.bpe_tokenizer)
                    self._augment_byte_trie(self._byte_trie, aug,
                                            getattr(self, "bpe_augment_unicode_range", None))
        return self._byte_trie

    def _augment_byte_trie(self, trie, aug_path, urange):
        """Surgically ADD a second tokenizer's tokens into an existing trie (optionally filtered to
        a unicode range LO-HI hex). English keeps the primary tokenizer's boundaries; the augmented
        script (e.g. Telugu from BLOOM) gets word-level patches instead of byte-fallback.

        The filter must be ALL-in-range, not any-in-range. The greedy walker commits at a trie
        dead-end and only ever tests whether a child exists, so inserting a token also makes every
        PREFIX of it walkable. A mixed-script token therefore grafts its leading run as a walkable
        path in whatever script that run belongs to: admitting BLOOM's ``b' 1853<telugu>'`` under an
        any-in-range filter makes ``' 1'`` walkable and shifts the boundary in every English
        ``" 1..."``, which re-segmented 71% of DCLM validation windows and cost +0.007 BPB.
        A single leading ASCII space is still allowed -- it only adds a child keyed by the target
        script's lead byte under the space node, which no other script can reach -- because
        word-initial tokens are most of the useful coverage (3,559 of Telugu's 6,694 in BLOOM).
        """
        from pathlib import Path as _P
        lo = hi = None
        if urange:
            # accept "0C00-0C7F" or a (lo, hi) sequence -- configs pass the latter
            if isinstance(urange, str):
                a, b = urange.split("-")
                lo, hi = int(a, 16), int(b, 16)
            else:
                lo, hi = (int(x, 16) if isinstance(x, str) else int(x) for x in urange)
        if aug_path.endswith(".json") or _P(aug_path).is_dir():
            from lingua.tokenizer import HFOffsetTokenizer
            atok = HFOffsetTokenizer(aug_path)
            tok_bytes = atok.iter_token_bytes()
        else:
            from lingua.tokenizer import TikTokenTokenizer
            enc = TikTokenTokenizer(aug_path).tkt_model
            tok_bytes = (enc.decode_single_token_bytes(i) for i in range(enc.n_vocab))
        n = n_mixed = 0
        for b in tok_bytes:
            if not b:
                continue
            if lo is not None:
                try:
                    s = b.decode("utf-8")
                except UnicodeDecodeError:
                    continue
                core = s[1:] if s.startswith(" ") else s
                if not core:
                    continue
                if not all(lo <= ord(c) <= hi for c in core):
                    n_mixed += any(lo <= ord(c) <= hi for c in core)
                    continue
            trie.insert(b)
            n += 1
        logger.info(f"byte-trie AUGMENTED with {n} tokens from {aug_path} (range={urange}); "
                    f"skipped {n_mixed} mixed-script tokens (their non-target prefix would have "
                    f"become walkable and moved boundaries outside the target script)")

    @property
    def byte_trie_base(self):
        """The trie as it was BEFORE augmentation (the plain primary-tokenizer trie).

        Returns the live trie when no augmentation is configured, so callers can always diff
        `byte_trie` against `byte_trie_base` and expect equality off the augmented script.
        """
        _ = self.byte_trie                      # force the build that populates the base copy
        return self._byte_trie_base if self._byte_trie_base is not None else self._byte_trie

    def assert_augment_isolation(self, texts, ignore_range=True):
        """Check that augmentation left non-target-script text byte-identically segmented.

        Parses each text through both tries and returns the list of indices that differ. With a
        correct all-in-range filter this is empty for any text containing no target-script
        characters, which is the property the "surgical graft" claim rests on -- verified rather
        than argued from UTF-8 lead-byte disjointness.
        """
        lo = hi = None
        if ignore_range and self.bpe_augment_unicode_range:
            ur = self.bpe_augment_unicode_range
            if isinstance(ur, str):
                a, b = ur.split("-")
                lo, hi = int(a, 16), int(b, 16)
            else:
                lo, hi = (int(x, 16) if isinstance(x, str) else int(x) for x in ur)
        bad = []
        for i, t in enumerate(texts):
            if lo is not None and any(lo <= ord(c) <= hi for c in t):
                continue                        # target-script text is SUPPOSED to change
            bs = list(t.encode())
            if self.byte_trie.greedy_tokenize_boundaries(bs) != \
               self.byte_trie_base.greedy_tokenize_boundaries(bs):
                bad.append(i)
        return bad

    @property
    def distill_pred(self):
        if self._distill_pred is None:
            assert self.bpe_distill_path, (
                "bpe_online_mode=distilled needs bpe_distill_path "
                "(build with: python -m apps.aunet.data.boundary_distill)"
            )
            from apps.aunet.data.boundary_distill import DistilledBoundaryPredictor
            self._distill_pred = DistilledBoundaryPredictor(self.bpe_distill_path)
        return self._distill_pred

    @property
    def entropy_patcher(self):
        if self._entropy_patcher is None:
            assert self.entropy_model_path, (
                "bpe_online_mode=entropy needs regex.entropy_model_path "
                "(a consolidated byte-LM dir; calibrate theta with "
                "python -m apps.aunet.data.entropy_patch)"
            )
            assert self.bpe_online_placement == "root", (
                "entropy patching is root-placement only (patch-start boundary -> leak-free)"
            )
            assert not self.bpe_online_committed_view, (
                "entropy patching is causal margin-0; bpe_online_committed_view is unnecessary "
                "(use model.patch_read_delay=0 with root placement)"
            )
            assert int(self.bpe_context_prefix) == 0, (
                "entropy patching needs bpe_context_prefix=0: the prefix region uses the offline "
                "real-BPE path, which requires a bpe_tokenizer that entropy mode does not load"
            )
            from apps.aunet.data.entropy_patch import EntropyPatcher
            self._entropy_patcher = EntropyPatcher(
                self.entropy_model_path, rule=self.entropy_rule, theta=self.entropy_theta,
                newline_reset=self.entropy_newline_reset,
            )
        return self._entropy_patcher

    @property
    def _entropy_em_gpu(self):
        """Lazily load the entropy byte-LM on GPU for the EVAL/prefill boundary path (entropy_gpu).
        Distinct from `entropy_patcher` (CPU per-seq): this uses the SAME batched GPU forward the
        training step uses, so eval boundaries == training boundaries (and it avoids the CPU
        windowing path that overflows max_seqlen on sliding-window entropy models)."""
        if self._entropy_em_gpu_obj is None:
            import torch
            from apps.aunet.data.entropy_patch import EntropyModel
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            self._entropy_em_gpu_obj = EntropyModel(self.entropy_model_path, device=dev)
        return self._entropy_em_gpu_obj

    def _entropy_gpu_boundary_positions(self, byte_seq: List[int]) -> List[int]:
        """Patch-START indices for ONE byte sequence via the GPU entropy model (eval path only).
        Long inputs are chunked with `_ctx` left-context overlap so the kept region keeps a full
        receptive field (the model's sliding_window) -> exact entropies and no max_seqlen overflow."""
        if not byte_seq:
            return []
        import torch
        from apps.aunet.data.entropy_patch import entropy_level_mask_gpu
        em = self._entropy_em_gpu
        n = len(byte_seq)
        cap = max(2, em.max_seqlen - 1)                       # max bytes/forward (+BOS = max_seqlen)
        ov = min(max(int(getattr(em, "_ctx", 0)) or 512, 1), cap - 1)  # left context = recep. field
        starts: List[int] = []
        pos = 0
        while pos < n:
            ctx_start = pos if pos == 0 else max(0, pos - ov)
            end = min(ctx_start + cap, n)     # window [ctx_start,end) capped at cap (+BOS<=max_seqlen)
            window = byte_seq[ctx_start:end]
            ids = torch.tensor([list(window)], dtype=torch.long)
            mask = entropy_level_mask_gpu(em, ids, self.entropy_rule, self.entropy_theta)[0].tolist()
            for i in range(pos - ctx_start, len(window)):     # skip prepended context region
                if mask[i]:
                    starts.append(ctx_start + i)
            pos = end
        return starts

    def _entropy_precomputed_starts(self, byte_seq: List[int]):
        """Patch-START indices for one byte sequence from the offline sqlite cache (Option B), keyed
        by md5(bytes). Returns a list on HIT, None on MISS. The sqlite handle is (re)opened per
        process so forked data workers each get their own read-only connection."""
        import os as _os
        if self._entropy_pre_pid != _os.getpid():
            import sqlite3 as _sql
            self._entropy_pre_db = _sql.connect(
                f"file:{self.entropy_precompute_path}?immutable=1&mode=ro", uri=True,
                check_same_thread=False)
            self._entropy_pre_pid = _os.getpid()
        import hashlib as _hl
        n = len(byte_seq)
        h = _hl.md5(bytes(byte_seq)).digest()
        row = self._entropy_pre_db.execute("SELECT m FROM b WHERE h=?", (h,)).fetchone()
        if row is None:
            self._entropy_pre_miss += 1
            if self._entropy_pre_miss <= 5 or self._entropy_pre_miss % 5000 == 0:
                logger.warning(f"entropy precompute MISS #{self._entropy_pre_miss} "
                               f"(len={n}); falling back. Cache should cover all consumed docs.")
            return None
        import numpy as _np
        bits = _np.unpackbits(_np.frombuffer(row[0], dtype=_np.uint8))[:n]
        return [int(i) for i in _np.nonzero(bits)[0]]

    def online_byte_boundaries(self, byte_seq: List[int], mode: Optional[str] = None) -> List[int]:
        """Causal patch boundaries (byte positions) over a raw byte list. `mode` defaults to
        self.bpe_online_mode ("bt" / "greedy" / "prefix_free" / "distilled"). Placement
        (self.bpe_online_placement): "before_root" -> token's last byte (index e-1); "root" ->
        next-token start (index e)."""
        if not byte_seq:
            return []
        m = mode if mode is not None else self.bpe_online_mode
        if m == "entropy":
            # Entropy patcher returns patch-START byte indices directly (root placement); no trie,
            # no end-exclusive transform. Index 0 is forced by online_levels_mask.
            if self.entropy_precompute_path:
                # Option B: read offline-precomputed boundaries by content hash (no entropy forward
                # in the loop). On a (rare) miss return [] so train.py's GPU override can still fill
                # it if entropy_gpu is also set; otherwise the doc gets one patch (logged).
                pre = self._entropy_precomputed_starts(byte_seq)
                return pre if pre is not None else []
            if self.entropy_gpu:
                # Option A: skip the CPU entropy model in the (forked) data workers; apps/aunet/
                # train.py overrides level_mask with a batched GPU forward. Placeholder = no boundaries.
                return []
            return self.entropy_patcher.boundary_positions(byte_seq)
        if m == "distilled":
            # V5: the predictor emits before-root positions directly (it imitates the offline
            # before-root mask); the placement transform below does not apply.
            assert self.bpe_online_placement == "before_root", "distilled mode is before_root-only"
            return self.distill_pred.boundary_positions(byte_seq)
        if m == "root_stats":
            assert self.bpe_online_placement == "before_root", "root_stats is before_root-only"
            assert getattr(self, "_root_stats", None) is not None, "root_stats mode needs _root_stats loaded"
            ends = self.byte_trie.boundaries(byte_seq, mode="root_stats", stats=self._root_stats,
                                             threshold=getattr(self, "_root_stats_threshold", 0.5),
                                             ctx_stats=getattr(self, "_root_stats_ctx", None))
        else:
            ends = self.byte_trie.boundaries(byte_seq, mode=(None if m in ("greedy", "", None) else m))
        # boundaries() returns end-exclusive lengths -> last-byte index = end-1 (before_root),
        # or the next-token start = end (root). root's final token would point at n; clamp to n-1.
        n = len(byte_seq)
        off = _placement_off(self.bpe_online_placement)
        return [min(e - off, n - 1) for e in ends if 0 < e <= n]

    def committed_patch_idx(self, byte_seq: List[int], mode: Optional[str] = None, commit_margin: int = 2) -> List[int]:
        """EXACT per-byte committed-patch index: number of patch boundaries the streaming
        ByteTrieIncrementalParser has COMMITTED after feeding byte t. This is precisely what the
        decoder's up() gathers at generation (its up() runs on the committed mask). The model's
        `patch_read_delay` is a constant-margin APPROXIMATION of this; this method is the ground
        truth (for the exact-data-path upgrade and for measuring the approximation). O(n*window)."""
        from apps.aunet.data.byte_trie import ByteTrieIncrementalParser
        m = mode if mode is not None else self.bpe_online_mode
        p = ByteTrieIncrementalParser(self.byte_trie, mode=m, commit_margin=commit_margin,
                                      placement=self.bpe_online_placement)
        out = []
        for b in byte_seq:
            p.feed(int(b))
            out.append(sum(1 for v in p.committed_levels() if v > 0))  # committed boundaries so far
        return out

    def online_committed_patch_idx(self, text: str, add_bos: int = 0, add_eos: int = 0,
                                   commit_margin: int = 2):
        """Per-byte SETTLED committed-patch count, ALIGNED like online_levels_mask (BOS at index 0,
        byte t at index t+add_bos, trailing EOS inherit the last count). Used as a 3rd data view ->
        repeat_idx in up()'s teacher-forced branch, so training reads the SAME committed patch the
        streaming decoder gathers in steady state (train/gen gap = 0). prefix-0 only.

        out[t] = number of patches the streaming parser has SETTLED (committed and won't backtrack)
        after byte t. Equivalent to the streaming ByteTrieIncrementalParser's frontier but O(n):
        the parser holds the last `commit_margin` token-ends speculative and commits the rest. We
        re-tokenize only the SPECULATIVE TAIL from the last committed token boundary (a true token
        boundary, so trie longest-match from there is identical to from 0), not the whole window
        every byte -> O(n * tail) instead of O(n * window). Monotone (the frontier only advances),
        causal (settled region is behind t), and <= cumsum repeat_idx it replaces (a subset of the
        final patches). Verified byte-identical to the full streaming parser. `commit_margin` MUST
        match the generation parser's effective margin (2 for bt; greedy forces 1 internally)."""
        import numpy as np
        assert int(self.bpe_context_prefix) == 0, (
            "online_committed_patch_idx is only defined for bpe_context_prefix == 0 "
            "(prefix-region committed index is a follow-up)"
        )
        byte_seq = list(text.encode())
        n = len(byte_seq)
        out = np.zeros(n + add_bos + add_eos, dtype=int)
        if n == 0:
            return out
        mode = None if self.bpe_online_mode in ("greedy", "", None) else self.bpe_online_mode
        margin = 1 if mode is None else commit_margin
        # Final (whole-doc) boundary byte-positions, ascending. The streaming-from-boundary
        # tokenization can occasionally place a boundary the whole-doc tokenization later revises
        # (a transient over-commit); cap committed_count at the count of FINAL boundaries <= t so
        # the index is strictly causal (never reads a future patch) and <= the cumsum repeat_idx.
        final_mask = self._online_levels_mask_bytes(byte_seq)
        final_bnds = [i for i, v in enumerate(final_mask) if v > 0]  # ascending byte positions
        committed_pos = 0     # byte index up to which token boundaries are settled (exclusive)
        committed_count = 0   # number of settled patches (streaming frontier)
        fb = 0                # pointer into final_bnds: count of final boundaries <= current byte
        for t in range(n):
            # tail = bytes from the last committed token boundary to the current byte; its
            # tokenization is the suffix of tokenize(byte_seq[:t+1]) when committed_pos is a token
            # boundary. Commit all but the last `margin` token-ends.
            tail = byte_seq[committed_pos:t + 1]
            ends = self.byte_trie.boundaries(tail, mode=mode)  # end-exclusive lengths within tail
            if len(ends) > margin:
                stable = len(ends) - margin            # number of token-ends now settled
                committed_pos += ends[stable - 1]      # advance frontier to the stable-th token end
                committed_count += stable
            while fb < len(final_bnds) and final_bnds[fb] <= t:
                fb += 1                                # #final boundaries at byte positions <= t
            out[t + add_bos] = min(committed_count, fb)  # causal cap: never exceed the final cumsum
        if add_eos:
            out[n + add_bos:] = out[n + add_bos - 1]
        return out

    def online_levels_mask(self, text: str, add_bos: int = 0, add_eos: int = 0):
        """Per-byte-position level mask using ONLINE (causal) boundaries, shaped like the
        offline `_get_levels_mask` output. For `bpe_context_prefix > 0` the first N bytes get
        OFFLINE real-BPE boundaries (a pre-tokenized context) and the rest get byte-trie online
        boundaries computed independently on the suffix (mirrors spacebyte's _bpe_online_iter).
        Single-level `bpe_*` strategy only (BPEByte) -> a binary boundary mask."""
        import numpy as np
        assert len(self.strategy) == 1 and list(self.strategy)[0].startswith("bpe"), (
            "online tokenization is only defined for a single bpe* strategy"
        )
        byte_seq = list(text.encode())
        n = len(byte_seq)
        P = min(max(int(self.bpe_context_prefix), 0), n)

        # Option A (entropy_gpu): this is the TRAINING data path (data.py tokenize). Skip the per-seq
        # CPU entropy forward in the (forked) data workers and emit a placeholder mask; apps/aunet/
        # train.py OVERRIDES level_mask with a single batched GPU forward (entropy_level_mask_gpu).
        # Eval/generation does NOT use this method (it uses _online_levels_mask_bytes), so it still
        # gets real boundaries. Train.py always overrides, so the placeholder content is irrelevant.
        if self.bpe_online_mode == "entropy" and self.entropy_gpu:
            level_mask = np.zeros(n + add_bos + add_eos, dtype=int)
            level_mask[0] = 1  # BOS boundary; fully replaced in the train step
            return level_mask

        bounds = set()
        if P > 0:
            # Offline real-BPE boundaries for the prefix region [0, P): reuse the char-based
            # offline path, map char offsets -> byte positions, keep those strictly inside P.
            off_char, _ = self.str_offset(text)
            char_ends = off_char[0] if (off_char and isinstance(off_char[0], list)) else off_char
            mapping = map_codepoint_to_byte(text)
            for o in char_ends:
                if 0 <= o < len(mapping):
                    bpos = int(mapping[o])
                    if bpos < P:
                        bounds.add(bpos)
            bounds.add(P - 1)  # close the prefix patch at the boundary
            # Online boundaries for the suffix, computed independently from byte P.
            for e in self.online_byte_boundaries(byte_seq[P:]):
                bounds.add(P + e)
        else:
            for e in self.online_byte_boundaries(byte_seq):
                bounds.add(e)

        if self.bpe_boundary_dropout > 0.0:
            if self.bpe_boundary_dropout_mode in ("prefix_safe", "token_safe"):
                # Re-parse instead of perturbing the mark set, so every patch stays inside the
                # vocabulary's prefix closure. Only valid without an offline context prefix.
                assert P == 0, "prefix_safe/token_safe dropout is incompatible with bpe_context_prefix>0"
                ends = self._prefix_safe_ends(byte_seq, text)
                off = _placement_off(self.bpe_online_placement)
                bounds = {min(e - off, n - 1) for e in ends if 0 < e <= n}
            else:
                bounds = self._jitter_boundaries(bounds, n, text)

        level_mask = np.zeros(n + add_bos + add_eos, dtype=int)
        for b in bounds:
            if 0 <= b < n:
                level_mask[b + add_bos] = 1
        level_mask[0] = 1  # BOS is always a (global) boundary, matching the offline path
        return level_mask

    def _prefix_safe_ends(self, byte_seq, text: str):
        """Stochastic re-parse that never leaves the vocabulary's prefix closure.

        OnlineBPE commits the LONGEST traversable trie path, so every patch it emits is an element
        of Prefix(R). Any *shorter* prefix of that path is also in Prefix(R) -- but a *longer* span
        is not, because the span only ended where the trie dead-ended. Legal jitter is therefore
        one-sided: we may cut early, never late. At each byte inside the walk we cut with
        probability `bpe_boundary_dropout` ("token_safe": only at `is_token` nodes, so each patch is
        a complete vocabulary entry, not merely a prefix of one); otherwise the walk runs to the
        dead-end exactly as greedy does.

        Consequence to budget for: patches only get shorter, so bytes/patch falls and the trunk sees
        more positions -- unlike `free` mode, this is NOT count-preserving. Returns end-exclusive
        patch ends, the same convention as ByteTrie.boundaries()."""
        import numpy as np, hashlib
        q = float(self.bpe_boundary_dropout)
        need_token = self.bpe_boundary_dropout_mode == "token_safe"
        h = hashlib.md5(text.encode("utf-8")).digest()
        seed = int.from_bytes(h[:8], "little") ^ (int(self.bpe_boundary_dropout_seed) & 0xFFFFFFFFFFFFFFFF)
        rng = np.random.default_rng(seed)
        root = self.byte_trie.root
        n = len(byte_seq)
        ends = []
        pos = 0
        while pos < n:
            node = root
            i = pos
            cut = None
            deepest_token = None
            while i < n:
                child = node.children.get(int(byte_seq[i]))
                if child is None:
                    break
                node = child
                i += 1
                if node.is_token:
                    deepest_token = i - pos
                if i - pos >= 1 and i < n and rng.random() < q:
                    if not need_token or node.is_token:
                        cut = i - pos          # cut early; the walked span is still a trie path
                        break
            if cut is not None:
                length = cut
            else:
                # no early cut: greedy's own commit point (dead-end, or end of input). In
                # token_safe mode fall back to the deepest complete vocabulary entry seen.
                length = i - pos
                if need_token and deepest_token is not None:
                    length = deepest_token
            length = max(1, length)
            pos += length
            ends.append(pos)
        return ends

    def _jitter_boundaries(self, bounds, n: int, text: str):
        """Train-only stochastic boundary dropout: resample WHERE the level-1 boundaries fall while
        (optionally) preserving HOW MANY there are. Each interior boundary is dropped with prob
        `bpe_boundary_dropout`; the same number is re-inserted uniformly over the free interior
        positions, so bytes/patch (and the trunk's sequence length) is unchanged and the ONLY
        variable that moves is boundary POSITION -- the axis the tokenizer-swap penalty tracks
        (PoC/tokenizer_swap_all_results.md: gemma vs llama3 on English is iso-granularity yet still
        costs -2.3 acc_norm). Deterministic in md5(text), like _hybrid_sample_boundary, so a resumed
        run reproduces the identical mask for the identical document."""
        import numpy as np, hashlib
        p = float(self.bpe_boundary_dropout)
        b = np.array(sorted(int(x) for x in bounds if 0 < int(x) < n), dtype=np.int64)
        if b.size == 0:
            return bounds
        h = hashlib.md5(text.encode("utf-8")).digest()
        seed = int.from_bytes(h[:8], "little") ^ (int(self.bpe_boundary_dropout_seed) & 0xFFFFFFFFFFFFFFFF)
        rng = np.random.default_rng(seed)
        keep = b[rng.random(b.size) >= p]
        n_dropped = int(b.size - keep.size)
        if self.bpe_boundary_dropout_keep_count and n_dropped > 0:
            occupied = np.zeros(n, dtype=bool)
            occupied[keep] = True
            free = np.flatnonzero(~occupied)
            free = free[free > 0]                       # never place/duplicate at position 0 (BOS)
            if free.size:
                add = rng.choice(free, size=min(n_dropped, free.size), replace=False)
                keep = np.concatenate([keep, add])
        out = set(int(x) for x in keep)
        if 0 in bounds:
            out.add(0)
        return out

    def _hybrid_sample_boundary(self, n: int, text: str) -> int:
        """Per-document DECODE-region start byte offset P (PoC hybrid tokenization). Deterministic:
        seeded from md5(text) ^ bpe_hybrid_seed so train and eval draw the SAME P for the same
        document and resume is exact (no dataloader RNG state to checkpoint). B1 uniform[0,n], B2
        n//2 (static), B3 uniform[n//3, 2n//3]."""
        import numpy as np, hashlib
        if n <= 0:
            return 0
        mode = self.bpe_hybrid_boundary
        if mode == "static_half":
            return n // 2
        h = hashlib.md5(text.encode("utf-8")).digest()
        seed = int.from_bytes(h[:8], "little") ^ (int(self.bpe_hybrid_seed) & 0xFFFFFFFFFFFFFFFF)
        rng = np.random.default_rng(seed)
        if mode == "uniform_mid":
            lo, hi = n // 3, (2 * n) // 3
            return int(rng.integers(lo, hi + 1)) if hi >= lo else n // 2
        # uniform_full (B1); rng.integers is [low, high) -> high=n+1 makes P=n (all-prefill) reachable.
        return int(rng.integers(0, n + 1))

    def hybrid_levels_mask(self, text: str, add_bos: int = 0, add_eos: int = 0, boundary: Optional[int] = None):
        """PoC hybrid prefill/decode boundaries with BACKWARD SNAP (spec §3.2). A raw byte offset b
        is sampled per-doc (training) OR given explicitly via `boundary` (eval sweep, e.g. int(frac*n));
        the PREFILL parser (offline real-BPE for "offline_leaf"/"offline_root", longest-match-bt
        for "bt") is run on the PREFIX byte[:b]; we then snap BACKWARD to `snap` = the end of the
        last WHOLE prefill token that finishes at or before b (0 => all-decode). Prefill tokens are
        kept intact in [0, snap); the DECODE parser (root_greedy) re-parses byte[snap:] independently,
        so the tail bytes [snap, b) of a straddling prefill token fall into the decode region (spec
        §3.2 rule 3 / §5.1). The two regions are a disjoint partition (no byte duplicated/dropped) and
        the greedy trie restarts at root at `snap` (leak-free at the split, cannot merge across it).
        Returns (level_mask, region_mask), both aligned like online_levels_mask (BOS at index 0);
        region_mask[i]=1 iff byte i is in the decode region [snap, n) (used only for eval-time
        Full/Partial BPB, not for the training loss)."""
        import numpy as np
        assert len(self.strategy) == 1 and list(self.strategy)[0].startswith("bpe"), (
            "hybrid tokenization is only defined for a single bpe* strategy"
        )
        byte_seq = list(text.encode())
        n = len(byte_seq)
        raw_b = self._hybrid_sample_boundary(n, text) if boundary is None else int(boundary)
        b = min(max(raw_b, 0), n)  # raw boundary (sampled at train, explicit at eval)

        # Prefill parse on the PREFIX byte[:b]; collect (mark_pos, end_excl) per token. mark_pos is
        # the before_root boundary byte (token's last byte); end_excl is the end-exclusive byte used
        # for the backward snap. Both parsers are NON-causal (leaky) by design (only prefill).
        prefill = []  # list[(mark_pos, end_excl)], all end_excl in (0, b]
        if b > 0:
            if self.bpe_hybrid_prefill == "bt":
                for e in self.byte_trie.boundaries(byte_seq[:b], mode="bt"):  # end-exclusive
                    if 0 < e <= b:
                        prefill.append((e - 1, e))
            else:
                # Offline real-BPE on the PREFIX text. A mid-UTF8 cut at b drops the partial trailing
                # char (errors="ignore"); those 1-3 bytes then fall into the decode region.
                prefix_text = bytes(byte_seq[:b]).decode("utf-8", errors="ignore")
                if prefix_text:
                    mapping = map_codepoint_to_byte(prefix_text)  # char idx -> LAST byte index of char
                    for o in self._bpe_end_offsets(prefix_text):  # last-char idx of each BPE token
                        if 0 <= o < len(mapping):
                            last_byte = int(mapping[o])
                            end_excl = last_byte + 1
                            if end_excl <= b:
                                prefill.append((last_byte, end_excl))

        # BACKWARD SNAP: decode starts at the last whole prefill-token boundary <= b (0 => all-decode).
        snap = max((e for _, e in prefill), default=0)

        # Prefill boundary placement: "offline_root" -> ROOT (mark the token START = end-exclusive e,
        # matching the decode region's root placement), else "offline_leaf" = before_root (token last
        # byte). The last token is clamped to snap-1 either way so it closes the prefill region cleanly.
        prefill_root = (self.bpe_hybrid_prefill == "offline_root")
        bounds = set()
        for last_byte, e in prefill:            # prefill tokens fully inside [0, snap)
            if e <= snap:
                mark = min(e, snap - 1) if prefill_root else last_byte
                if 0 <= mark < n:
                    bounds.add(mark)            # last mark == snap-1 closes the prefill region
        for e in self.online_byte_boundaries(byte_seq[snap:], mode="greedy"):  # causal decode re-parse
            bounds.add(snap + e)

        level_mask = np.zeros(n + add_bos + add_eos, dtype=int)
        for bd in bounds:
            if 0 <= bd < n:
                level_mask[bd + add_bos] = 1
        level_mask[0] = 1  # BOS boundary

        region_mask = np.zeros(n + add_bos + add_eos, dtype=int)
        if snap < n:
            region_mask[snap + add_bos : n + add_bos] = 1  # decode bytes [snap, n); BOS stays prefill
        return level_mask, region_mask

    def str_offset(self, text: str):
        offsets = []
        for strat, pat_str in zip(self.strategy, self.patterns):
            if strat.startswith("bpe"):
                offsets.append(self._bpe_end_offsets(text))
                continue
            start_pat_str, end_pat_str = pat_str
            tmp_offsets = []
            
            if start_pat_str is not None:
                start_matches = start_pat_str.finditer(text, concurrent=True)
                tmp_offsets.extend([match.start() for match in start_matches])
            
            if end_pat_str is not None:
                args = [1]
                if strat == "word":
                    args = list(map(int, self.strategy[strat].split('@')[1].split('-')))

                end_pat_str = end_pat_str.finditer(text, concurrent=True)
                end_match = [match.end()-1 for n, match in enumerate(end_pat_str) if any(n%mod == 0 for mod in args)]
                tmp_offsets.extend(end_match)
            
            tmp_offsets.sort()
            offsets.append(tmp_offsets)

        if len(offsets) > 1:
            pool_level = deque()
            not_empty = [len(off) > 0 for off in offsets]
            _offsets = deque()
            while any(not_empty):
                _max = -1
                recorded_i = -1
                same_should_pop = []
                for i, off in enumerate(offsets):
                    if not_empty[i] and off[-1] == _max:
                        same_should_pop.append(recorded_i)
                        recorded_i = i
                    if not_empty[i] and off[-1] > _max:
                        _max = off[-1]
                        recorded_i = i
                pool_level.appendleft(recorded_i)
                _offsets.appendleft(offsets[recorded_i].pop())
                not_empty[recorded_i] = bool(offsets[recorded_i])
                for i in same_should_pop:
                    offsets[i].pop()
                    not_empty[i] = bool(offsets[i])
            offsets = _offsets
        else:
            offsets = offsets[0]
            pool_level = [0] * len(offsets)
        
        return offsets, pool_level

    def _bpe_end_offsets(self, text: str) -> List[int]:
        """Character index of the LAST character of each llama3 BPE token.

        This is the "before_root" (br) boundary placement: the patch boundary sits on the
        final character of each BPE token, mirroring the word strategy's `match.end()-1`.
        Returns a strictly-ascending list of char indices in [0, len(text)-1]; tokens that
        split a single multibyte character collapse onto one boundary.
        """
        if not text:
            return []
        # get_token_offsets returns the START char offset of each token (with split-char
        # correction). The end char of token i is start[i+1]-1; the last token ends at len-1.
        _, start_offsets = self.bpe_tokenizer.get_token_offsets(text)
        n = len(text)
        end_offsets = [start_offsets[j + 1] - 1 for j in range(len(start_offsets) - 1)]
        end_offsets.append(n - 1)
        out: List[int] = []
        prev = -1
        for o in end_offsets:
            o = min(max(o, 0), n - 1)
            if o > prev:
                out.append(o)
                prev = o
        return out

    def make_incremental_parser(self, window: int = 8192, commit_margin: int = 2) -> "BPEIncrementalBTParser":
        """A streaming incremental patch-boundary parser matching THIS model's training rule.

        Dispatches on `bpe_online_mode` / `bpe_online_placement`: byte-trie (greedy or bt),
        entropy, distilled, or offline real-BPE. Only the bt arm actually backtracks; the
        causal arms commit immediately. (Historic name: `make_incremental_bt_parser`.)

        BPE merges can shift retroactively as bytes arrive, so a token-end is only *committed*
        as a boundary once a later byte proves it stable. `commit_margin` token-ends at the
        tail are held speculative (not committed) each step: llama3 is merge-rank BPE, so a
        single new byte can re-segment a prefix and move a boundary back across the *previous*
        token-end (e.g. " qu"|"ic" -> " quick"); margin=2 keeps both ambiguous tokens
        speculative so generation never commits a boundary it must later retract. (margin=1
        is enough for longest-match BPE but NOT for llama3.) `finalize()` ignores the margin
        and commits everything. Teacher-forced eval (HellaSwag/ARC-E loglikelihood) does NOT
        need this parser at all — it scores the full known text via the offline prefill path.
        """
        assert self.bpe_tokenizer is not None or (self.bpe_online and self.bpe_online_mode == "entropy"), (
            "make_incremental_parser requires a 'bpe*' strategy (or online entropy mode)"
        )
        # Experiment hook: override the streaming commit_margin via env (BT_COMMIT_MARGIN). Only
        # affects GENERATION (the bt loop); loglikelihood/letter-likelihood use the offline path.
        import os as _os
        commit_margin = int(_os.environ.get("BT_COMMIT_MARGIN", commit_margin))
        if self.bpe_online:
            # ONLINE-trained model: generation must reproduce the SAME causal boundaries the
            # model trained on (not offline real-BPE). Same streaming interface, so it drops
            # straight into apps/aunet/generate_bt.py:online_bt_loop.
            if self.bpe_online_mode == "entropy":
                # Entropy boundaries are fully causal (margin 0): the byte-LM decides at byte t from
                # x_{<t}, never revised, so the bt loop's rollback machinery never fires.
                from apps.aunet.data.entropy_patch import EntropyIncrementalParser
                return EntropyIncrementalParser(self.entropy_patcher)
            if self.bpe_online_mode == "distilled":
                # V5: per-byte decision is a pure function of the trailing window — everything
                # commits instantly, the bt loop's rollback machinery never fires.
                from apps.aunet.data.boundary_distill import DistilledIncrementalParser
                return DistilledIncrementalParser(self.distill_pred)
            from apps.aunet.data.byte_trie import ByteTrieIncrementalParser
            return ByteTrieIncrementalParser(
                self.byte_trie, mode=self.bpe_online_mode, window=window,
                commit_margin=commit_margin, placement=self.bpe_online_placement,
            )
        return BPEIncrementalBTParser(self, window=window, commit_margin=commit_margin)

    # Backward-compatible alias for the historic name.
    make_incremental_bt_parser = make_incremental_parser

    # ---- O(1) incremental decode boundaries (root_greedy decode; the only implementation) -------
    # BUG this fixes: `get_levels_mask_gen` re-parses the WHOLE accumulated prefix per decoded byte
    # and keeps only `[-1]`. For the byte-trie arms that last position is ALWAYS a boundary, because
    # `greedy_tokenize_boundaries` closes the trailing partial patch (`boundaries.append(n)` -- right
    # when scoring a finished sequence, wrong mid-generation, where the tail patch is still open).
    # Measured on a 149-byte sentence with each arm's own params.json: BPEByte decode-emulated
    # boundary rate 1.000 vs batch 0.134 (129/149 mismatches), i.e. it generated at 1.0x compression
    # instead of ~4.4x. AU-Net2's regex path has no such forced close (0.128 vs 0.128, 0 mismatches),
    # so this is BPEByte-only and the fix below deliberately leaves the regex arm untouched.
    #
    # Under greedy + root placement the decision is final the moment a byte arrives: byte t starts a
    # patch iff it cannot extend the current trie path. One cursor per sequence, O(1) per byte, no
    # buffer re-tokenization. Adapted from IncGreedyRoot on lingua branch
    # worktree-bpebyte-inference-bottleneck (apps/aunet/bench/fast_decode.py).
    def _inc_parse_ok(self) -> bool:
        """True for the arm this decoder is exact for: online greedy byte-trie, ROOT placement.

        For that arm the trie cursor is THE decode implementation (2026-10-06): the boundary of
        byte t is final the moment byte t arrives, so the cached generator marks it immediately,
        and the prompt's last byte gets the same causal mark in get_levels_mask_prefill. There is
        no switch: the former AUNET_INC_PARSE env var is no longer read. (Before 2026-10-05 the
        cached path marked every generated byte a boundary, and lm-eval generate_until ran the
        online re-prefill loop, which commits each boundary one token-end late; verified on
        long-context / CUTE / FLORES / G2P that scores are unchanged within run-to-run noise.)"""
        return bool(
            self.bpe_online
            and self.bpe_online_mode in ("greedy", "", None)
            and self.bpe_online_placement == "root"
            and int(getattr(self, "bpe_context_prefix", 0)) == 0
            and not getattr(self, "online_level2", None)
            and not (getattr(self, "bpe_boundary_dropout", 0.0) > 0.0
                     and getattr(self, "bpe_boundary_dropout_eval", False))
        )

    def _inc_prime(self, byte: List[List[int]]) -> None:
        """One trie cursor per sequence, walked over the prompt so decode continues mid-patch."""
        if not self._inc_parse_ok():
            self._inc_nodes = None
            return
        root = self.byte_trie.root
        self._inc_nodes = []
        # causal mark of each prompt's LAST byte (1 iff it started a new patch): get_levels_mask
        # closes the trailing partial token, so it marks the last byte even mid-token
        self._inc_last_start = []
        for b in byte:
            node, started = None, 1
            for x in b:
                x = int(x)
                if node is not None and x in node.children:
                    node, started = node.children[x], 0
                else:
                    node, started = (root.children.get(x) if x < 256 else None), 1
            self._inc_nodes.append(node)
            self._inc_last_start.append(started)

    def _inc_feed(self, byte: List[int]) -> List[int]:
        """Advance every sequence by one byte; 1 iff that byte starts a new patch (root placement)."""
        root = self.byte_trie.root
        out = []
        for i, nb in enumerate(byte):
            nb = int(nb)
            node = self._inc_nodes[i]
            if node is not None and nb in node.children:
                self._inc_nodes[i] = node.children[nb]
                out.append(0)
            else:
                self._inc_nodes[i] = root.children.get(nb) if nb < 256 else None
                out.append(1)
        return out

    def get_levels_mask_prefill(self, byte: List[List[int]], size: Optional[int] = None, force_first: bool = False) -> Any:
        self.prefill_byte = []
        levels_mask = []
        # Optional: force the ANSWER tail of specific sequences into ONE patch (no internal
        # boundary), keyed by the exact token tuple so batching order doesn't matter. Set by
        # the eval loglikelihood path (atomic_answer) to score the answer as one local patch,
        # eliminating any byte-trie backtracking/splitting inside it. None -> normal behaviour.
        atomic = getattr(self, "_atomic_tail", None)
        # Optional hybrid: the QUESTION/context is tokenized with bt (it's fully available, so
        # backtracking is fine), but the ANSWER/continuation is tokenized greedily (causal, no
        # backtracking -- it can't look ahead at answer bytes it hasn't "generated" yet). Keyed
        # by token tuple -> answer start index. None -> normal behaviour.
        ans_greedy = getattr(self, "_answer_greedy_tail", None)
        # Committed-mask scoring: same hybrid boundaries as ans_greedy, but ALSO record the answer
        # byte positions so Generator.prefill can apply the gap=0 repeat_idx correction (subtract
        # the boundary that needed 1 future byte). Keyed by token tuple -> answer start.
        committed = getattr(self, "_committed_tail", None)        # greedy answer, margin-1 correction
        # Causal root-statistics answer mode: question=bt, answer=root_stats (leak-free, no retrain).
        root_stats = getattr(self, "_root_stats_tail", None)
        # Offline-question hybrid (faithful eval for a hybrid prefill/decode model): the QUESTION is
        # tokenized with OFFLINE real-BPE (the model's prefill regime), the ANSWER greedy (its decode
        # regime). Keyed by token tuple -> answer start. None -> off.
        offline_q = getattr(self, "_offline_question_tail", None)
        # Greedy-question (matches a root_greedy/C_online model's training): QUESTION tokenized greedy
        # (causal), ANSWER greedy. The "native" prompt tokenization for a greedy-everywhere model.
        greedy_q = getattr(self, "_greedy_question_tail", None)
        # Offline-ROOT-question (matches an "offline_root" prefill hybrid model): QUESTION = offline real-BPE
        # with ROOT placement (boundary at token START = before_root shifted +1), ANSWER greedy.
        offline_rq = getattr(self, "_offline_root_question_tail", None)
        # MATCHED eval for committed-view-TRAINED models (v1_committed): score the WHOLE sequence
        # with bt boundaries + the streaming-bt committed index (margin 2) as repeat_idx for BOTH
        # gather and position, replicating the committed-view training up() exactly. Keyed by token
        # tuple -> 1 (marker). delta = cumsum_bt - committed over the full sequence.
        committed_view = getattr(self, "_committed_view_tail", None)
        any_delta = committed is not None
        any_cv = committed_view is not None
        ans_delta: List[int] = []                                # flat per-position committed delta
        cv_delta_list: List[int] = []                            # flat full-seq committed-view delta
        self._inc_prime(byte)
        inc_last = getattr(self, "_inc_last_start", None) if self._inc_nodes is not None else None
        for i_seq, b in enumerate(byte):
            self.prefill_byte.append(deque(b, maxlen=size))
            cv = committed_view.get(tuple(b)) if committed_view is not None else None
            ag = ans_greedy.get(tuple(b)) if ans_greedy is not None else None
            cm = committed.get(tuple(b)) if committed is not None else None
            rs = root_stats.get(tuple(b)) if root_stats is not None else None
            oq = offline_q.get(tuple(b)) if offline_q is not None else None
            gq = greedy_q.get(tuple(b)) if greedy_q is not None else None
            orq = offline_rq.get(tuple(b)) if offline_rq is not None else None
            split = next((x for x in (ag, cm, rs, oq, gq, orq) if x is not None), None)
            _others_none = ag is None and cm is None and rs is None
            q_offline = (oq is not None) and _others_none and gq is None and orq is None
            q_greedy = (gq is not None) and _others_none and oq is None and orq is None
            q_offline_root = (orq is not None) and _others_none and oq is None and gq is None
            ans_mode = ("root_stats" if rs is not None else
                        "greedy")
            if split is not None and 0 < split < len(b):
                saved = self.bpe_online_mode
                try:
                    if q_offline or q_offline_root:
                        ctx = self._offline_levels_mask(list(b[:split]))  # question: OFFLINE real-BPE (before_root)
                        if q_offline_root:                                # shift +1 -> ROOT placement
                            shifted = [0] * len(ctx)
                            for i in range(len(ctx) - 1):
                                if ctx[i]:
                                    shifted[i + 1] = 1
                            ctx = shifted
                    else:
                        self.bpe_online_mode = "greedy" if q_greedy else "bt"  # question: greedy | bt
                        ctx = self.get_levels_mask(list(b[:split]))
                    self.bpe_online_mode = ans_mode
                    ans = self.get_levels_mask(list(b[split:]))   # answer: greedy / bt / root_stats
                finally:
                    self.bpe_online_mode = saved
                level_mask = list(ctx) + list(ans)
                level_mask[split - 1] = 1                         # close question at the q/a split
            else:
                level_mask = self.get_levels_mask(b)
                if inc_last is not None and len(level_mask) > 1:
                    # exact causal mark for the prompt's last byte (decode continues from it). A
                    # prompt ending mid-token (e.g. "...is") otherwise gets a patch start there and
                    # the root_greedy model emits EOS with p~1. Scoring is unaffected: the final
                    # position predicts nothing that is scored.
                    level_mask[-1] = inc_last[i_seq]
                if atomic is not None:
                    a = atomic.get(tuple(b))
                    if a is not None and 0 < a < len(level_mask):
                        level_mask[a - 1] = 1                     # close the prompt's last patch
                        for j in range(a, len(level_mask) - 1):
                            level_mask[j] = 0                     # no boundary inside the answer
                        level_mask[len(level_mask) - 1] = 1       # close the single answer patch
            if force_first:
                level_mask[0] = max(level_mask)
            if any_delta:
                # before_root gap=0: a boundary byte e-1 must read the PREVIOUS patch (exclude its
                # own boundary, which was generated by the next byte e), so the byte after the
                # boundary is scored without it -- but bytes further on keep it. delta = boundary
                # mask in the answer region (committed[t] = cumsum[t] - mask[t]). cm -> greedy answer
                # tokenization.
                start = cm
                doc_delta = [0] * len(level_mask)
                if start is not None and 0 < start < len(level_mask):
                    for j in range(start, len(level_mask)):
                        doc_delta[j] = level_mask[j]
                ans_delta.extend(doc_delta)
            if any_cv:
                cv_doc = [0] * len(level_mask)
                if cv is not None:
                    committed_cnt = self.committed_patch_idx(list(b), mode="bt", commit_margin=2)
                    cum = 0
                    for t in range(len(level_mask)):
                        cum += level_mask[t]
                        c = committed_cnt[t] if t < len(committed_cnt) else cum
                        cv_doc[t] = max(0, cum - c)
                cv_delta_list.extend(cv_doc)
            levels_mask.append(level_mask)
        levels_mask = sum(levels_mask, [])
        self._committed_answer_delta = ans_delta if any_delta else None
        self._committed_view_delta = cv_delta_list if any_cv else None
        return levels_mask
    
    def get_levels_mask_gen(self, byte: List[int]) -> Any:
        assert hasattr(self, "prefill_byte"), "You should call get_levels_mask_prefill before get_levels_mask_gen"
        assert len(byte) == len(self.prefill_byte), "You should call get_levels_mask_prefill with the same size before get_levels_mask_gen"
        
        if getattr(self, "_inc_nodes", None) is not None:
            # Keep prefill_byte in step (other code reads it) but take the mask from the cursors.
            for b, new_b in zip(self.prefill_byte, byte):
                b.append(new_b)
            return self._inc_feed(byte)
        levels_mask = []
        for b, new_b in zip(self.prefill_byte, byte):
            b.append(new_b)
            levels_mask.append(self.get_levels_mask(list(b))[-1])
        return levels_mask

    def get_levels_mask(self, byte: List[int]) -> Any:
        # Cache layer (see __init__): boundaries are pure in (scheme, mode, bytes), so memoize.
        if self._seg_cache is not None:
            # tuple() not bytes(): the byte-model vocab includes BOS/EOS (256/257), out of byte range.
            k = (self._seg_sig, self.bpe_online_mode, tuple(byte))
            v = self._seg_cache.get(k)
            if v is not None:
                return list(v)
            r = self._compute_levels_mask(byte)
            self._seg_cache[k] = r
            self._seg_cache_dirty = True
            return list(r)
        return self._compute_levels_mask(byte)

    def _compute_levels_mask(self, byte: List[int]) -> Any:
        # ONLINE-trained model: the prefill / loglikelihood path must use the SAME causal
        # byte-trie boundaries the model trained on, NOT offline real-BPE — otherwise teacher-
        # forced MC scoring (HellaSwag/ARC-E acc_norm, incl. mid-training milestones) feeds the
        # model boundaries it never saw (online != offline on repeats / whitespace / etc.).
        if self.bpe_online:
            return self._online_levels_mask_bytes(byte)
        return self._offline_levels_mask(byte)

    def _online_levels_mask_bytes(self, byte: List[int]) -> List[int]:
        n = len(byte)
        if n == 0:
            return []
        # TRAIN/EVAL ALIGNMENT: training (`online_levels_mask`) runs the byte-trie on `text.encode()`
        # ONLY -- special tokens (BOS/EOS, id >= 256) are never fed to the trie; BOS is added as a
        # separate forced boundary slot and the text boundaries are shifted past it. At eval the byte
        # list is `encode(..., add_bos=True)` = [BOS, *text]; feeding BOS to the trie dead-ends it and
        # forces a SPURIOUS boundary on the first content byte the model never saw at train. Match
        # training: peel leading special tokens, mark each as its own (global) boundary, segment the
        # remaining real bytes independently, and shift. (For loglikelihood this is exactly the BOS.)
        # OLD_EVAL_NO_BOS_PEEL=1 reproduces the pre-7bbeac6 eval: feed BOS to the trie (dead-ends it ->
        # spurious boundary on the FIRST content byte = 2nd-position mask=1, BOS@0 unset). Diagnostic
        # only, for the old-vs-new eval comparison; default (unset) = the correct BOS-peel.
        import os as _os
        if not _os.environ.get("OLD_EVAL_NO_BOS_PEEL"):
            s = 0
            while s < n and byte[s] >= 256:
                s += 1
            if s > 0:
                tail = self._online_levels_mask_bytes(byte[s:])   # trie sees real bytes only, as in train
                return [1] * s + list(tail)
        P = min(max(int(self.bpe_context_prefix), 0), n)
        mode = None if self.bpe_online_mode in ("greedy", "", None) else self.bpe_online_mode
        lm = [0] * n
        if P > 0:
            # Offline real-BPE boundaries for the pre-tokenized context [0, P).
            off = self._offline_levels_mask(byte[:P])
            for i in range(min(P, len(off))):
                lm[i] = off[i]
            lm[P - 1] = max(lm[P - 1], 1)  # close the prefix patch
            suffix = byte[P:]
        else:
            suffix = byte
        # Causal boundaries for the online region. distilled (V5) emits before-root positions
        # directly; trie modes return end-exclusive ends. Placement: before_root -> last byte
        # (e-1); root -> next-token start (e), clamped to the last byte of the sequence.
        base = P
        if self.bpe_online_mode == "entropy":
            # Patch-start positions from the byte-LM entropy rule (root placement). Causal == train.
            # NOTE: this is the EVAL / loglikelihood / generation path (get_levels_mask). It must
            # compute REAL boundaries (the entropy_gpu placeholder must NOT short-circuit here -- that
            # returned an all-zero mask -> one giant patch -> broken eval).
            if self.entropy_precompute_path:
                # Option B: offline cache (same boundaries as training). On miss, fall back to the
                # GPU model so eval is still correct for any doc not in the cache.
                pre = self._entropy_precomputed_starts(suffix)
                if pre is None:
                    pre = self._entropy_gpu_boundary_positions(suffix)
                for p in pre:
                    lm[base + p] = 1
                return lm
            if self.entropy_gpu:
                # Compute boundaries with the GPU entropy model: the SAME forward training uses
                # (entropy_level_mask_gpu), so eval boundaries == training boundaries, and it avoids
                # the CPU windowing path that overflows max_seqlen on sliding-window entropy models.
                for p in self._entropy_gpu_boundary_positions(suffix):
                    lm[base + p] = 1
                return lm
            # CPU path (full-attention entropy models): warm this path's seg-cache with
            # apps/aunet/precompute_segcache.py to keep eval fast.
            for p in self.entropy_patcher.boundary_positions(suffix):
                lm[base + p] = 1
            return lm
        if self.bpe_online_mode == "distilled":
            for p in self.distill_pred.boundary_positions(suffix):
                lm[base + p] = 1
            return lm
        off = _placement_off(self.bpe_online_placement)
        if mode == "root_stats":
            # CAUSAL before_root using the precomputed P(commit|node) table (no lookahead leak).
            assert self.bpe_online_placement == "before_root", "root_stats is before_root-only"
            assert getattr(self, "_root_stats", None) is not None, "root_stats needs _root_stats"
            ends = self.byte_trie.boundaries(suffix, mode="root_stats", stats=self._root_stats,
                                             threshold=getattr(self, "_root_stats_threshold", 0.5),
                                             ctx_stats=getattr(self, "_root_stats_ctx", None))
        else:
            ends = self.byte_trie.boundaries(suffix, mode=mode)
        if self.bpe_boundary_dropout > 0.0 and self.bpe_boundary_dropout_eval:
            # Same rule as training, so the model is scored on the boundary distribution it was
            # trained on. `_jitter_boundaries` / `_prefix_safe_ends` seed off md5 of the text, and
            # `suffix` here IS text.encode() (specials were peeled above), so the seed matches.
            ns = len(suffix)
            _text = bytes(bytearray(suffix)).decode("utf-8", "surrogateescape")
            if self.bpe_boundary_dropout_mode in ("prefix_safe", "token_safe"):
                assert P == 0, "prefix_safe/token_safe dropout is incompatible with bpe_context_prefix>0"
                bounds = {min(e - off, ns - 1) for e in self._prefix_safe_ends(suffix, _text)
                          if 0 < e <= ns}
            else:
                bounds = {min(e - off, ns - 1) for e in ends if 0 < e <= ns}
                bounds = self._jitter_boundaries(bounds, ns, _text)
            for b in bounds:
                if 0 <= b < ns:
                    lm[base + b] = 1
            return lm
        for e in ends:
            if 0 < e <= len(suffix):
                lm[min(base + e - off, n - 1)] = 1
        return lm

    def _offline_levels_mask(self, byte: List[int]) -> Any:
        adjusted_bytes, start, end = shrink_to_valid_bytes(byte)

        txt_sgm = []
        flag = False
        for idx, b in enumerate(adjusted_bytes):
            if b > 255:
                if flag:
                    txt_sgm.append(idx)
                    flag = False
            else:
                if not flag:
                    txt_sgm.append(idx)
                    flag = True
        if flag:
            txt_sgm.append(len(adjusted_bytes))

        try:
            txt_seq = [bytes(adjusted_bytes[s:e]).decode("utf-8") for s, e in zip(txt_sgm[:-1:2], txt_sgm[1::2])]
        except Exception as e:
            txt_seq = [bytes(adjusted_bytes[s:e]).decode("utf-8", errors="replace") for s, e in zip(txt_sgm[:-1:2], txt_sgm[1::2])]
            logger.warning("Failed to decode a byte segment with UTF-8. Falling back to replacement characters. Error: %s", e)

        levels_mask = list(map(self._get_levels_mask, txt_seq))
        _levels_mask = [0] * len(adjusted_bytes)
        for s, e, level_mask in zip(txt_sgm[:-1:2], txt_sgm[1::2], levels_mask):
            _levels_mask[s:e] = level_mask[:]
        levels_mask = _levels_mask
       
        if start is not None:
            levels_mask = [0]*start + levels_mask
        if end is not None:
            levels_mask = levels_mask + [0]*(end*-1) 

        return levels_mask
    
    def _get_levels_mask(self, text: str):
        offsets, pool_level = self.str_offset(text)
        mapping = map_codepoint_to_byte(text)
        return self.__get_levels_mask(offsets, pool_level, mapping)

    def __get_levels_mask(self, offsets: List[int], pool_level: List[int], mapping: List[int]):
        levels_mask = [0] * (mapping[-1]+1)
        for i, off in enumerate(offsets):
            levels_mask[mapping[off]] = pool_level[i] + 1
        return levels_mask


class BPEIncrementalBTParser:
    """Backtracking streaming parser for BPEByte `:bt` generation.

    Feed bytes one at a time with `step(byte)`. Internally it re-tokenizes a bounded suffix
    window of the byte buffer with the llama3 BPE tokenizer each step and **commits** patch
    boundaries only for token-ends that are stable — every token-end except the last (the
    final token may still grow/merge as more bytes arrive). `step()` returns the boundary
    positions that became committed on this byte (possibly referring to earlier positions,
    i.e. a retroactive correction = backtracking). `finalize()` commits the trailing token.

    Invariant (verified): after `finalize()`, `self.levels` equals the offline
    `RegexPool.get_levels_mask(full_bytes)` for the same byte sequence.

    Note: integrating retroactive corrections into `PackedHierarchicalCausalTransformerGenerator`
    requires the generator to re-pool revised tail patches; that wiring is a follow-up. The
    parser itself (this class) is the reusable component.
    """

    def __init__(self, pool: "RegexPool", window: int = 4096, commit_margin: int = 2):
        assert pool.bpe_tokenizer is not None
        self.pool = pool
        self.window = window
        self.commit_margin = commit_margin  # # of tail token-ends held speculative each step
        self.buf: List[int] = []
        self.levels: List[int] = []   # committed pooling level per byte position
        self._committed = 0           # number of byte positions whose level is finalized

    def _recompute(self, final: bool) -> None:
        while len(self.levels) < len(self.buf):
            self.levels.append(0)
        start = max(0, len(self.buf) - self.window)
        lm = self.pool.get_levels_mask(self.buf[start:])
        ends_local = [i for i, v in enumerate(lm) if v > 0]
        if not ends_local:
            return
        if final:
            stable_upper_local = len(lm)  # exclusive bound: commit everything
        else:
            # Hold the last `commit_margin` token-ends speculative (merge-rank BPE can
            # re-segment back across them). Need at least margin+1 token-ends to commit any.
            if len(ends_local) <= self.commit_margin:
                return
            stable_upper_local = ends_local[-self.commit_margin]  # exclusive bound
        # Authoritatively rewrite the in-window stable region (true backtracking: a position
        # that is no longer a token-end after later merges gets reset to 0).
        for i in range(start, start + stable_upper_local):
            if i < len(self.levels):
                self.levels[i] = lm[i - start]
        self._committed = max(self._committed, start + stable_upper_local)

    def step(self, byte: int):
        """Append one byte; return list of (abs_position, level) for the in-window stable
        region, reflecting any retroactive (backtracked) revisions made on this byte."""
        self.buf.append(byte)
        start = max(0, len(self.buf) - self.window)
        self._recompute(final=False)
        return [(i, self.levels[i]) for i in range(start, self._committed) if self.levels[i] > 0]

    def finalize(self) -> List[int]:
        """Commit the trailing (last) token's boundary; return the full per-byte level list."""
        self._recompute(final=True)
        return list(self.levels)

    # ------------------------------------------------------------------ #
    # Online-generation interface (mirrors spacebyte_feasibility's        #
    # IncrementalTrieTokenizer: feed / snapshot / restore / pos_at_root). #
    # Used by apps/aunet/generate_bt.py for before_root:bt generation.    #
    # ------------------------------------------------------------------ #
    @property
    def pos_at_root(self) -> int:
        """Start of the still-growing (speculative) token = first uncommitted byte
        position. Snapshots strictly below this can be GC'd: the committed region
        never changes again, so they can never be a rollback target."""
        return self._committed

    def feed(self, byte: int) -> int:
        """Append one byte and re-stabilize. Returns the new committed length
        (`self._committed`). The authoritative committed boundary view is then
        `committed_levels()` — read it after every feed rather than accumulating the
        return value: `_recompute` can RETRACT a boundary inside the committed region
        when a later byte triggers a backward BPE re-merge (e.g. "hello wor"->"world"
        moves the boundary off the 'r'), so the committed set changes in both
        directions. The online generation loop resyncs its mask from
        `committed_levels()` each step and rolls back on the earliest change before the
        sampled byte."""
        self.buf.append(byte)
        self._recompute(final=False)
        return self._committed

    def committed_levels(self) -> List[int]:
        """Authoritative per-byte level list over the committed region [0, _committed).
        Boundaries here match the offline `get_levels_mask` of the full sequence
        restricted to this region (verified); the still-growing final token is excluded."""
        return list(self.levels[:self._committed])

    def snapshot(self) -> Any:
        """O(window) copy of parser state for O(1) rollback (vs reset()+replay)."""
        return (list(self.buf), list(self.levels), self._committed)

    def restore(self, snap: Any) -> None:
        buf, levels, committed = snap
        self.buf = list(buf)
        self.levels = list(levels)
        self._committed = committed