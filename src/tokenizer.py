"""A tokenizer written for this project, with public ``encode`` / ``decode``.

The main code never calls the ``encode`` / ``decode`` methods of the SDK: it
only uses ``get_logits_from_input_ids`` and the paths of the tokenizer files
(``get_path_to_vocab_file`` and, when it exists, ``get_path_to_merges_file``).

* *Byte-level BPE* (Qwen, GPT-2, Llama 3, ...): the text is split in words
  with a regular expression, every word is turned into bytes, and the merges
  of ``merges.txt`` are applied in order of priority.
* Without merges (or for *SentencePiece* vocabularies) the text is cut with
  a greedy longest-match on the bytes of the vocabulary. The result is
  always a valid sequence of tokens for the same text, possibly not the
  canonical one.

Results are cached (words and whole texts), which matters because the same
prompt header is encoded again for every request.
"""

import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Optional, Sequence, Union

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from .vocabulary import (
    STYLE_BYTELEVEL,
    Vocabulary,
    VocabularyError,
    bytes_to_unicode,
)

# Pre-tokenization of Qwen2 / GPT-4 style tokenizers, written for the
# standard `re` module: letters are [^\W\d_] and numbers are \d (instead of
# \p{L} and \p{N}); every digit is a word of its own.
QWEN_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|(?:(?![^\W\d_]|\d|[\r\n])[\s\S])?[^\W\d_]+"
    r"|\d"
    r"| ?(?:(?![^\W\d_]|\d)\S)+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


def read_merges(path: Union[str, Path]) -> list[tuple[str, str]]:
    """Read a ``merges.txt`` file (one ``left right`` pair per line)."""
    pairs: list[tuple[str, str]] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.rstrip("\n")
            if not line or line.startswith("#version"):
                continue
            parts = line.split(" ")
            if len(parts) == 2:
                pairs.append((parts[0], parts[1]))
    return pairs


def _merges_from_tokenizer_json(
    path: Union[str, Path],
) -> list[tuple[str, str]]:
    """Read the merges stored in a ``tokenizer.json`` file."""
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        raw = data["model"]["merges"]
    except (OSError, ValueError, KeyError, TypeError):
        return []
    pairs: list[tuple[str, str]] = []
    for entry in raw:
        if isinstance(entry, str):
            parts = entry.split(" ")
            if len(parts) == 2:
                pairs.append((parts[0], parts[1]))
        elif isinstance(entry, list) and len(entry) == 2:
            pairs.append((str(entry[0]), str(entry[1])))
    return pairs


def _optional_path(model: Any, getter_name: str) -> Optional[str]:
    """Call an optional path getter of the SDK; None if it is missing."""
    getter = getattr(model, getter_name, None)
    if getter is None:
        return None
    try:
        return str(getter())
    except Exception:  # file not published for this model, no network...
        return None


class Tokenizer(BaseModel):
    """Convert text to token ids and back.

    Attributes:
        vocab: The vocabulary (token <-> bytes).
        merges: BPE merges in priority order (byte-level vocabularies).
        pattern: Regex that splits text in words before the merges; the
            default is the Qwen2 / GPT-4 one.
        nfc: Apply Unicode NFC normalization first (as Qwen does).
        cache_size: Maximum number of cached words and texts.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    vocab: Vocabulary
    merges: list[tuple[str, str]] = Field(default_factory=list, repr=False)
    pattern: Optional[str] = None
    nfc: bool = True
    cache_size: int = Field(default=4096, ge=0)

    _ranks: dict[tuple[str, str], int] = PrivateAttr(default_factory=dict)
    _splitter: Any = PrivateAttr(default=None)
    _words: dict[str, tuple[int, ...]] = PrivateAttr(default_factory=dict)
    _texts: dict[str, tuple[int, ...]] = PrivateAttr(default_factory=dict)

    def model_post_init(self, __context: Any) -> None:
        """Prepare the merge ranks and the word splitter."""
        self._ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        if self.vocab.style == STYLE_BYTELEVEL:
            self._splitter = re.compile(self.pattern or QWEN_PATTERN)

    # -- construction -----------------------------------------------------

    @classmethod
    def from_files(
        cls,
        vocab_path: Union[str, Path],
        merges_path: Optional[Union[str, Path]] = None,
        tokenizer_path: Optional[Union[str, Path]] = None,
    ) -> "Tokenizer":
        """Build a tokenizer from the files of a Hugging Face model.

        ``tokenizer.json`` is only a fallback, for the vocabulary or the
        merges when ``vocab.json`` / ``merges.txt`` are not available.

        Raises:
            VocabularyError: If no vocabulary can be loaded.
        """
        try:
            vocab = Vocabulary.from_file(vocab_path)
        except VocabularyError:
            if tokenizer_path is None:
                raise
            vocab = Vocabulary.from_file(tokenizer_path)
        merges: list[tuple[str, str]] = []
        if merges_path is not None:
            try:
                merges = read_merges(merges_path)
            except OSError:
                merges = []
        if not merges and tokenizer_path is not None:
            merges = _merges_from_tokenizer_json(tokenizer_path)
        return cls(vocab=vocab, merges=merges)

    @classmethod
    def from_model(cls, model: Any) -> "Tokenizer":
        """Build a tokenizer with the public path getters of the SDK."""
        vocab_path = model.get_path_to_vocab_file()
        merges_path = _optional_path(model, "get_path_to_merges_file")
        try:
            return cls.from_files(vocab_path, merges_path)
        except VocabularyError:
            tokenizer_path = _optional_path(
                model, "get_path_to_tokenizer_file"
            )
            return cls.from_files(vocab_path, merges_path, tokenizer_path)

    # -- encoding -----------------------------------------------------------

    def encode(self, text: str) -> list[int]:
        """Convert text to token ids."""
        cached = self._texts.get(text)
        if cached is not None:
            return list(cached)
        if self._splitter is not None:
            normalized = (
                unicodedata.normalize("NFC", text) if self.nfc else text
            )
            ids: list[int] = []
            for word in self._splitter.findall(normalized):
                ids.extend(self._encode_word(word))
        else:
            ids = self._greedy(text.encode("utf-8"))
        if len(self._texts) >= self.cache_size:
            self._texts.clear()
        if self.cache_size > 0:
            self._texts[text] = tuple(ids)
        return ids

    def _encode_word(self, word: str) -> tuple[int, ...]:
        cached = self._words.get(word)
        if cached is not None:
            return cached
        data = word.encode("utf-8")
        if not self._ranks:
            ids = self._greedy(data)
        else:
            char_of = bytes_to_unicode()
            ids = []
            for symbol in self._merge([char_of[byte] for byte in data]):
                token_id = self.vocab.token_to_id.get(symbol)
                if token_id is None:  # should not happen: spell the bytes
                    byte_of = {c: b for b, c in char_of.items()}
                    ids.extend(self._greedy(bytes(byte_of[c] for c in symbol)))
                else:
                    ids.append(token_id)
        if len(self._words) >= self.cache_size:
            self._words.clear()
        if self.cache_size > 0:
            self._words[word] = tuple(ids)
        return tuple(ids)

    def _merge(self, symbols: list[str]) -> list[str]:
        """Apply the BPE merges, the best-ranked pair first."""
        ranks = self._ranks
        while len(symbols) > 1:
            best_rank: Optional[int] = None
            best_pair: Optional[tuple[str, str]] = None
            for pair in zip(symbols, symbols[1:]):
                rank = ranks.get(pair)
                if rank is not None and (
                    best_rank is None or rank < best_rank
                ):
                    best_rank, best_pair = rank, pair
            if best_pair is None:
                break
            first, second = best_pair
            merged: list[str] = []
            index = 0
            while index < len(symbols):
                if (
                    index < len(symbols) - 1
                    and symbols[index] == first
                    and symbols[index + 1] == second
                ):
                    merged.append(first + second)
                    index += 2
                else:
                    merged.append(symbols[index])
                    index += 1
            symbols = merged
        return symbols

    def _greedy(self, data: bytes) -> list[int]:
        """Cut bytes with the longest tokens of the vocabulary."""
        ids: list[int] = []
        position = 0
        longest = self.vocab.max_token_len
        bytes_to_id = self.vocab.bytes_to_id
        while position < len(data):
            for size in range(min(longest, len(data) - position), 0, -1):
                token_id = bytes_to_id.get(data[position:position + size])
                if token_id is not None:
                    ids.append(token_id)
                    position += size
                    break
            else:
                position += 1  # no token for this byte: skip it
        return ids

    # -- decoding -----------------------------------------------------------

    def decode(self, ids: Sequence[int]) -> str:
        """Convert token ids back to text (special tokens are dropped)."""
        raw = b"".join(self.vocab.id_to_bytes.get(int(i), b"") for i in ids)
        return raw.decode("utf-8", errors="replace")

    def token_text(self, token_id: int) -> str:
        """Text of one token, for display."""
        return self.vocab.piece_of(token_id)
