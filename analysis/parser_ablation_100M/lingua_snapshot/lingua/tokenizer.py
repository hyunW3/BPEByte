# Copyright (c) Meta Platforms, Inc. and affiliates.

import abc
from copy import copy
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple
import logging
import os

from sentencepiece import SentencePieceProcessor
import tiktoken
from tiktoken.load import load_tiktoken_bpe

logger = logging.getLogger(__name__)


def _gpt2_bytes_to_unicode_inverse():
    """Inverse of GPT-2's reversible bytes<->unicode map, shared by all ByteLevel BPE tokenizers.
    Returns {unicode_char: byte_value} so a remapped vocab token string can be decoded to raw bytes.
    """
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


@dataclass
class TokenizerArgs:
    name: str = "bytes"
    path: Optional[str] = None


class Tokenizer(abc.ABC):
    @abc.abstractmethod
    def encode(self, tokens, add_bos, add_eos):
        pass

    @abc.abstractmethod
    def decode(self, tokens):
        pass

    @abc.abstractmethod
    def get_token_offsets(
        self, text: str, tokens: Optional[List[int]] = None
    ) -> Tuple[List[str], List[int]]:
        """Return the offsets of the tokens in the original text. Only used for evaluation."""
        pass


class MockTokenizer(Tokenizer):
    n_words: int = 256

    def encode(self, tokens, add_bos, add_eos):
        return tokens


class ByteTokenizer(Tokenizer):
    def __init__(self):
        self.bos_id = 256
        self.eos_id = 257
        self.n_words = 258

    def encode(self, s: str, add_bos: bool = False, add_eos: bool = False):
        tokens = [self.bos_id] * add_bos + list(s.encode()) + [self.eos_id] * add_eos
        return tokens

    def decode(self, tokens: List[int]):
        byte_tokens = bytes([t for t in tokens if t < 256])
        return byte_tokens.decode("utf-8", errors="backslashreplace")

    def get_token_offsets(
        self, text: str, tokens: Optional[List[int]] = None
    ) -> Tuple[List[str], List[int]]:
        if tokens is None:
            tokens = self.encode(text)

        decoded_chars, offsets = [], []
        byte_pos = 0
        for token in tokens:
            if token < 256:
                char = bytes([token]).decode("utf-8", errors="ignore")
                if char:
                    decoded_chars.append(char)
                    offsets.append(byte_pos)
                byte_pos += len(char.encode("utf-8"))

        return decoded_chars, offsets


class SentencePieceTokenizer(Tokenizer):
    def __init__(self, model_path: str) -> None:
        assert os.path.isfile(model_path), model_path
        self.sp_model = SentencePieceProcessor(model_file=model_path)

        logger.info(f"Reloaded SentencePiece model from {model_path}")

        # BOS / EOS token IDs
        self.n_words: int = self.sp_model.vocab_size()
        self.bos_id: int = self.sp_model.bos_id()
        self.eos_id: int = self.sp_model.eos_id()
        self.pad_id: int = self.sp_model.pad_id()
        logger.info(
            f"#words: {self.n_words} - BOS ID: {self.bos_id} - EOS ID: {self.eos_id}"
        )
        assert self.sp_model.vocab_size() == self.sp_model.get_piece_size()

    def encode(self, s: str, add_bos: bool, add_eos: bool):
        assert type(s) is str
        tokens = (
            [self.bos_id] * add_bos + self.sp_model.encode(s) + [self.eos_id] * add_eos
        )
        return tokens

    def decode(self, tokens: List[int]):
        return self.sp_model.decode(tokens)

    def get_token_offsets(
        self, text: str, tokens: Optional[List[int]] = None
    ) -> Tuple[List[str], List[int]]:
        pieces = self.sp_model.encode_as_immutable_proto(text).pieces
        substrs = [p.surface for p in pieces]
        offsets = [p.begin for p in pieces]
        return substrs, offsets


DEFAULT_TIKTOKEN_PATTERN = r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
DEFAULT_TIKTOKEN_SPECIAL_TOKENS = {
    "<|begin_of_text|>": 0,
    "<|end_of_text|>": 1,
    "<|fim_prefix|>": 2,
    "<|fim_middle|>": 3,
    "<|fim_end_fill|>": 253,
    "<|fim_pad|>": 254,
    "<|fim_suffix|>": 255,
}
TIKTOKEN_MAX_ENCODE_CHARS = 400_000


class TikTokenTokenizer(Tokenizer):

    def __init__(self, model_path: str) -> None:
        mergeable_ranks = load_tiktoken_bpe(model_path)
        all_special_tokens_with_ids = copy(DEFAULT_TIKTOKEN_SPECIAL_TOKENS)
        missing_ids = set(range(256)) - set(all_special_tokens_with_ids.values())
        for id in missing_ids:
            all_special_tokens_with_ids[f"<|reserved_special_token_{id}|>"] = id
        for name in all_special_tokens_with_ids:
            all_special_tokens_with_ids[name] += len(mergeable_ranks)

        self.tkt_model = tiktoken.core.Encoding(
            name=Path(model_path).stem,
            pat_str=DEFAULT_TIKTOKEN_PATTERN,
            mergeable_ranks=mergeable_ranks,
            special_tokens=all_special_tokens_with_ids,
        )

        self.bos_id: int = self.tkt_model.encode_single_token("<|begin_of_text|>")
        self.eos_id: int = self.tkt_model.encode_single_token("<|end_of_text|>")

        self.n_words: int = self.tkt_model.n_vocab

        logger.info(
            f"#words: {self.n_words} - BOS ID: {self.bos_id} - EOS ID: {self.eos_id}"
        )

    def encode(self, s: str, add_bos: bool, add_eos: bool):
        assert isinstance(s, str)

        subs = []
        for i in range(0, len(s), TIKTOKEN_MAX_ENCODE_CHARS):
            subs.append(s[i : i + TIKTOKEN_MAX_ENCODE_CHARS])
        return (
            [self.bos_id] * add_bos
            + sum(self.tkt_model.encode_ordinary_batch(subs), start=[])
            + [self.eos_id] * add_eos
        )

    def decode(self, tokens: List[int]):
        return self.tkt_model.decode(tokens)

    def get_token_offsets(
        self, text: str, tokens: Optional[List[int]] = None
    ) -> Tuple[List[str], List[int]]:
        if tokens is not None:
            token_bytes = self.tkt_model.decode_tokens_bytes(tokens)
        else:
            token_bytes = self.tkt_model.decode_tokens_bytes(
                self.tkt_model.encode(text, allowed_special="all")
            )

        text_len, offsets = 0, []
        for token in token_bytes:
            offsets.append(max(0, text_len - (0x80 <= token[0] < 0xC0)))
            text_len += sum(1 for c in token if not 0x80 <= c < 0xC0)
        substrs = [text[s:e] for s, e in zip(offsets, offsets[1:] + [None])]
        return substrs, offsets


class HFOffsetTokenizer(Tokenizer):
    """Wraps a HuggingFace `tokenizers` fast tokenizer (tokenizer.json), exposing the subset of
    the Tokenizer interface the BPEByte patcher uses: get_token_offsets + n_words + encode/decode.

    This lets BPEByte use NON-tiktoken patch boundaries at eval time (e.g. an HF
    tokenizer.json) without retraining. get_token_offsets returns CHARACTER start-offsets,
    matching TikTokenTokenizer's contract; the patcher's _bpe_end_offsets dedups split-char
    tokens, so byte-level BPE offset quirks are handled downstream.
    """

    def __init__(self, model_path: str) -> None:
        from tokenizers import Tokenizer as _HFTokenizer

        p = Path(model_path)
        if p.is_dir():
            p = p / "tokenizer.json"
        self._tok = _HFTokenizer.from_file(str(p))
        self.n_words: int = self._tok.get_vocab_size()
        self.bos_id: int = -1
        self.eos_id: int = -1
        # Keep the raw json so the online byte-trie can recover each token's RAW byte sequence.
        # Byte-level BPE (GPT-2/Qwen) stores vocab tokens in the bytes->unicode remapped
        # space, so a naive tok.encode("utf-8") is WRONG; we invert the mapping in iter_token_bytes.
        import json as _json

        with open(p, "r", encoding="utf-8") as _f:
            self._spec = _json.load(_f)
        dec = (self._spec.get("decoder") or {}).get("type")
        self._byte_level = dec == "ByteLevel"
        # SentencePiece/metaspace tokenizers (Gemma, Llama-SP) encode space as U+2581 and raw bytes
        # as "<0xNN>" tokens -> detect so iter_token_bytes recovers those correctly (not naive utf-8).
        _nd = _json.dumps([self._spec.get("normalizer"), self._spec.get("decoder")], ensure_ascii=False)
        self._metaspace = (not self._byte_level) and ("▁" in _nd)
        self._special = {t.get("content") for t in (self._spec.get("added_tokens") or [])}
        logger.info(
            f"HFOffsetTokenizer loaded: {p} (vocab {self.n_words}, "
            f"byte_level={self._byte_level}, metaspace={self._metaspace})"
        )

    def iter_token_bytes(self):
        """Yield the RAW byte sequence of every model-vocab token, for building the online byte-trie.

        For ByteLevel BPE the vocab keys are GPT-2 bytes->unicode strings; invert that map to get
        the true bytes. For other HF BPEs fall back to utf-8. Added/special tokens (kept separate
        in the json) are skipped so they don't pollute the trie.
        """
        model = self._spec.get("model") or {}
        vocab = model.get("vocab") or self._tok.get_vocab()
        if self._byte_level:
            decoder = _gpt2_bytes_to_unicode_inverse()
            for tok in vocab:
                try:
                    yield bytes(decoder[c] for c in tok)
                except KeyError:
                    continue  # non-byte-level entry (e.g. a special token) -> skip
        elif self._metaspace:
            # SentencePiece (Gemma/Llama-SP): space is U+2581; raw bytes are "<0xNN>" tokens.
            import re as _re

            _bf = _re.compile(r"^<0x([0-9A-Fa-f]{2})>$")
            for tok in vocab:
                if tok in self._special:
                    continue  # <bos>/<eos>/<unusedNN>/... -> not a real byte sequence
                m = _bf.match(tok)
                if m:
                    yield bytes([int(m.group(1), 16)])
                else:
                    b = tok.replace("▁", " ").encode("utf-8", errors="ignore")
                    if b:
                        yield b
        else:
            for tok in vocab:
                bs = tok.encode("utf-8", errors="ignore")
                if bs:
                    yield bs

    def encode(self, s: str, add_bos: bool = False, add_eos: bool = False):
        return self._tok.encode(s).ids

    def decode(self, tokens: List[int]):
        return self._tok.decode(tokens)

    def get_token_offsets(
        self, text: str, tokens: Optional[List[int]] = None
    ) -> Tuple[List[str], List[int]]:
        enc = self._tok.encode(text)
        offsets = [s for (s, _e) in enc.offsets]
        substrs = [text[s:e] for (s, e) in enc.offsets]
        return substrs, offsets


def build_tokenizer(name: str, path: Optional[str] = None) -> Tokenizer:
    if name == "bytes":
        return ByteTokenizer()
    elif name == "mock":
        return MockTokenizer()
    elif name == "sp":
        return SentencePieceTokenizer(path)
    elif name == "tiktoken":
        return TikTokenTokenizer(path)
    elif name == "hf":
        return HFOffsetTokenizer(path)
    else:
        raise NotImplementedError(f"{name} tokenizer type is not implemented")
