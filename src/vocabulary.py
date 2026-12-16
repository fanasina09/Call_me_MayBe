"""Vocabulary handling for byte-level BPE tokenizers (such as Qwen's).

The vocabulary file maps token strings to ids. Token strings use the GPT-2
"bytes to unicode" alphabet (a leading space is shown as ``Ġ`` for example).
This module converts every token back to the raw bytes it stands for and
precomputes the sets of token ids needed by the constrained decoder.
"""

import json
from functools import lru_cache
from pathlib import Path
from typing import Optional, Union

import numpy as np
import numpy.typing as npt

IntArray = npt.NDArray[np.int64]

_NUMBER_BYTES = frozenset(b"0123456789.-")
_TERMINATOR_FIRST_BYTES = frozenset(b",} \t\r\n")
_BACKSLASH = 0x5C
_QUOTE = b'"'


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


def _is_string_safe(raw: bytes) -> bool:
    """Tell whether raw bytes can appear unescaped inside a JSON string."""
    return all(byte >= 0x20 and byte != _BACKSLASH for byte in raw)


def _to_array(values: list[int]) -> IntArray:
    return np.array(sorted(values), dtype=np.int64)


class Vocabulary:
    """Token id <-> raw bytes correspondence plus decoding helper sets.

    Attributes:
        id_to_bytes: Raw bytes of every usable token id.
        bytes_to_id: Reverse mapping (raw bytes to token id).
        max_token_len: Length in bytes of the longest token.
        numeric_ids: Tokens made only of ``0-9``, ``.`` and ``-``.
        terminator_ids: Tokens that may follow a number (``,``, ``}``, ...).
        string_safe_ids: Tokens usable as-is inside a JSON string.
        string_end_ids: Tokens containing the closing quote of a string.
        string_end_prefix: For each such token, the bytes before the quote.
    """

    def __init__(self, token_to_id: dict[str, int]) -> None:
        """Build the vocabulary from a ``token string -> id`` mapping."""
        byte_of = {char: byte for byte, char in bytes_to_unicode().items()}
        self.id_to_bytes: dict[int, bytes] = {}
        self.bytes_to_id: dict[bytes, int] = {}
        for token, token_id in token_to_id.items():
            raw = self._token_to_bytes(token, byte_of)
            if not raw:
                continue
            self.id_to_bytes[token_id] = raw
            self.bytes_to_id.setdefault(raw, token_id)
        self.max_token_len = max(
            (len(raw) for raw in self.id_to_bytes.values()), default=1
        )
        self.string_end_prefix: dict[int, bytes] = {}
        self._build_sets()

    @staticmethod
    def _token_to_bytes(token: str, byte_of: dict[str, int]) -> bytes:
        """Convert a vocabulary string to raw bytes (empty if unusable)."""
        if token.startswith("<|") and token.endswith("|>"):
            return b""
        try:
            return bytes(byte_of[char] for char in token)
        except KeyError:
            return b""

    def _build_sets(self) -> None:
        numeric: list[int] = []
        terminators: list[int] = []
        safe: list[int] = []
        ends: list[int] = []
        for token_id, raw in self.id_to_bytes.items():
            if all(byte in _NUMBER_BYTES for byte in raw):
                numeric.append(token_id)
            if raw[0] in _TERMINATOR_FIRST_BYTES:
                terminators.append(token_id)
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
        self.terminator_ids = _to_array(terminators)
        self.string_safe_ids = _to_array(safe)
        self.string_end_ids = _to_array(ends)

    @classmethod
    def from_file(cls, path: Union[str, Path]) -> "Vocabulary":
        """Load the vocabulary JSON file returned by the SDK.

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
        return cls(token_to_id)

    def text_of(self, token_id: int) -> Optional[str]:
        """Return the ASCII text of a token, or None if it has none."""
        raw = self.id_to_bytes.get(token_id)
        if raw is None:
            return None
        try:
            return raw.decode("ascii")
        except UnicodeDecodeError:
            return None
