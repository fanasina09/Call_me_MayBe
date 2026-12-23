"""Vocabulary handling for byte-level BPE and SentencePiece tokenizers.

The vocabulary file maps token strings to ids. Two writing conventions are
supported, so models other than Qwen can be used:

* ``bytelevel`` (GPT-2, Qwen, Llama 3, ...): token strings use the GPT-2
  "bytes to unicode" alphabet (a leading space is shown as ``Ġ``).
* ``sentencepiece`` (Llama 2, Mistral, ...): a leading space is shown as
  ``▁`` and bytes without a token are written ``<0x41>``.

This module converts every token back to the raw bytes it stands for and
precomputes the sets of token ids needed by the constrained decoder.
"""

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Optional, Union

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field

IntArray = npt.NDArray[np.int64]

STYLE_BYTELEVEL = "bytelevel"
STYLE_SENTENCEPIECE = "sentencepiece"

_NUMBER_BYTES = frozenset(b"0123456789.-")
_TERMINATOR_FIRST_BYTES = frozenset(b",}] \t\r\n")
_QUOTE = b'"'
_COMMA = ord(",")
_CLOSE_BRACKET = ord("]")
_BYTE_TOKEN = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")
_SPACE_MARK = "\u2581"


class VocabularyError(Exception):
    """Raised when the vocabulary file cannot be loaded."""


@lru_cache(maxsize=1)
def bytes_to_unicode() -> dict[int, str]:
    """Return the GPT-2 byte to printable-unicode-character mapping."""
    kept = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    chars = kept[:]
    extra = 0
    for byte in range(256):
        if byte not in kept:
            kept.append(byte)
            chars.append(256 + extra)
            extra += 1
    return {byte: chr(char) for byte, char in zip(kept, chars)}


def detect_style(tokens: Iterable[str]) -> str:
    """Guess the writing convention of a vocabulary."""
    has_space_mark = False
    for token in tokens:
        if "\u0120" in token:
            return STYLE_BYTELEVEL
        if _SPACE_MARK in token:
            has_space_mark = True
    return STYLE_SENTENCEPIECE if has_space_mark else STYLE_BYTELEVEL


def _is_string_safe(raw: bytes) -> bool:
    """Tell whether raw bytes may be part of a string value.

    String values are generated as raw text (backslashes included, which
    regular expressions need) and escaped by ``json`` when the result file
    is written, so only control characters are refused.
    """
    return not raw or min(raw) >= 0x20


def _to_array(values: list[int]) -> IntArray:
    return np.array(sorted(values), dtype=np.int64)


class Vocabulary(BaseModel):
    """Token id <-> raw bytes correspondence plus decoding helper sets.

    Build it with ``Vocabulary.from_tokens`` or ``Vocabulary.from_file``.

    Attributes:
        token_to_id: The vocabulary as written in the file.
        style: ``bytelevel`` or ``sentencepiece`` (detected when ``auto``).
        id_to_bytes: Raw bytes of every usable token id.
        bytes_to_id: Reverse mapping (raw bytes to token id).
        max_token_len: Length in bytes of the longest token.
        size: Number of tokens in the vocabulary file.
        numeric_ids: Tokens made only of ``0-9``, ``.`` and ``-``.
        numeric_candidates: ``(id, text)`` of those tokens, computed once.
        terminator_ids: Tokens that may follow a number (``,``, ``}``, ...).
        string_safe_ids: Tokens usable inside a string value (any text
            without control characters or double quote).
        string_end_ids: Tokens containing the closing quote of a string.
        string_end_prefix: For each such token, the bytes before the quote.
        comma_ids: Tokens starting with a comma (next item of an array).
        close_bracket_ids: Tokens starting with ``]`` (end of an array).
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    token_to_id: dict[str, int] = Field(repr=False)
    style: str = "auto"
    id_to_bytes: dict[int, bytes] = Field(default_factory=dict, repr=False)
    bytes_to_id: dict[bytes, int] = Field(default_factory=dict, repr=False)
    max_token_len: int = 1
    size: int = 0
    # Arrays of token ids (numpy arrays: typed as Any for pydantic).
    numeric_ids: Any = Field(default=None, repr=False)
    numeric_candidates: list[tuple[int, str]] = Field(
        default_factory=list, repr=False
    )
    terminator_ids: Any = Field(default=None, repr=False)
    string_safe_ids: Any = Field(default=None, repr=False)
    string_end_ids: Any = Field(default=None, repr=False)
    string_end_prefix: dict[int, bytes] = Field(
        default_factory=dict, repr=False
    )
    comma_ids: Any = Field(default=None, repr=False)
    close_bracket_ids: Any = Field(default=None, repr=False)

    def model_post_init(self, __context: Any) -> None:
        """Convert every token to bytes and build the id sets."""
        if self.style == "auto":
            self.style = detect_style(self.token_to_id)
        self.size = len(self.token_to_id)
        byte_of = {char: byte for byte, char in bytes_to_unicode().items()}
        for token, token_id in self.token_to_id.items():
            raw = self._token_to_bytes(token, byte_of)
            if not raw:
                continue
            self.id_to_bytes[token_id] = raw
            self.bytes_to_id.setdefault(raw, token_id)
        self.max_token_len = max(
            (len(raw) for raw in self.id_to_bytes.values()), default=1
        )
        self._build_sets()

    def _token_to_bytes(self, token: str, byte_of: dict[str, int]) -> bytes:
        """Convert a vocabulary string to raw bytes (empty if unusable)."""
        if self.style == STYLE_SENTENCEPIECE:
            match = _BYTE_TOKEN.match(token)
            if match:
                return bytes([int(match.group(1), 16)])
            if len(token) > 2 and token[0] == "<" and token[-1] == ">":
                return b""  # special token: <s>, </s>, <unk>, ...
            return token.replace(_SPACE_MARK, " ").encode("utf-8")
        if token.startswith("<|") and token.endswith("|>"):
            return b""  # special token
        try:
            return bytes(byte_of[char] for char in token)
        except KeyError:
            return b""

    def _build_sets(self) -> None:
        numeric: list[int] = []
        terminators: list[int] = []
        safe: list[int] = []
        ends: list[int] = []
        commas: list[int] = []
        brackets: list[int] = []
        for token_id, raw in self.id_to_bytes.items():
            first = raw[0]
            if all(byte in _NUMBER_BYTES for byte in raw):
                numeric.append(token_id)
            if first in _TERMINATOR_FIRST_BYTES:
                terminators.append(token_id)
            if first == _COMMA:
                commas.append(token_id)
            elif first == _CLOSE_BRACKET:
                brackets.append(token_id)
            quote = raw.find(_QUOTE)
            head = raw if quote < 0 else raw[:quote]
            if not _is_string_safe(head):
                continue
            if quote < 0:
                safe.append(token_id)
            else:
                ends.append(token_id)
                self.string_end_prefix[token_id] = head
        self.numeric_ids = _to_array(numeric)
        self.numeric_candidates = [
            (token_id, self.id_to_bytes[token_id].decode("ascii"))
            for token_id in self.numeric_ids.tolist()
        ]
        self.terminator_ids = _to_array(terminators)
        self.string_safe_ids = _to_array(safe)
        self.string_end_ids = _to_array(ends)
        self.comma_ids = _to_array(commas)
        self.close_bracket_ids = _to_array(brackets)

    @classmethod
    def from_tokens(
        cls, token_to_id: dict[str, int], style: str = "auto"
    ) -> "Vocabulary":
        """Build a vocabulary from a ``token string -> id`` mapping."""
        return cls(token_to_id=token_to_id, style=style)

    @classmethod
    def from_file(
        cls, path: Union[str, Path], style: str = "auto"
    ) -> "Vocabulary":
        """Load a ``vocab.json`` (or the vocabulary of a ``tokenizer.json``).

        Raises:
            VocabularyError: If the file is missing or malformed.
        """
        try:
            with open(path, encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, ValueError) as exc:
            raise VocabularyError(
                f"Cannot read vocabulary file '{path}': {exc}"
            ) from exc
        if isinstance(data, dict) and isinstance(data.get("model"), dict):
            data = data["model"].get("vocab")  # tokenizer.json layout
        if not isinstance(data, dict):
            raise VocabularyError(
                f"Vocabulary file '{path}' must contain a JSON object."
            )
        try:
            token_to_id = {str(k): int(v) for k, v in data.items()}
        except (TypeError, ValueError) as exc:
            raise VocabularyError(
                f"Vocabulary file '{path}' has invalid token ids."
            ) from exc
        return cls.from_tokens(token_to_id, style)

    def text_of(self, token_id: int) -> Optional[str]:
        """Return the ASCII text of a token, or None if it has none."""
        raw = self.id_to_bytes.get(token_id)
        if raw is None:
            return None
        try:
            return raw.decode("ascii")
        except UnicodeDecodeError:
            return None

    def piece_of(self, token_id: int) -> str:
        """Return the text of a token for display (never fails)."""
        raw = self.id_to_bytes.get(token_id)
        if raw is None:
            return ""
        return raw.decode("utf-8", errors="replace")
