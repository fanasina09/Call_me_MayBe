"""Tests of our tokenizer (encode / decode) and of vocabulary styles."""

import json
from pathlib import Path

import pytest

from src.tokenizer import QWEN_PATTERN, Tokenizer, read_merges
from src.vocabulary import Vocabulary, bytes_to_unicode, detect_style

from .fakes import make_sentencepiece_vocab_file, make_vocab_file


def _bpe_tokenizer() -> Tokenizer:
    chars = bytes_to_unicode()
    tokens = {chars[byte]: byte for byte in range(256)}
    for text in ("he", "ll", "hell", "hello", " w"):
        piece = "".join(chars[b] for b in text.encode())
        tokens[piece] = len(tokens)
    merges = [
        ("h", "e"), ("l", "l"), ("he", "ll"), ("hell", "o"), ("\u0120", "w"),
    ]
    return Tokenizer(vocab=Vocabulary.from_tokens(tokens), merges=merges)


def test_bpe_applies_merges_in_rank_order() -> None:
    tok = _bpe_tokenizer()
    ids = tok.encode("hello world")
    pieces = [tok.token_text(i) for i in ids]
    assert pieces == ["hello", " w", "o", "r", "l", "d"]
    assert tok.decode(ids) == "hello world"


@pytest.mark.parametrize(
    "text",
    ["", "a", "Hello, World! 12345", "  spaces  ", "tab\tand\nnewline",
     "accents: é à ü", "emoji 😀 ok", "regex \\d+ [a-z]", 'quote " here'],
)
def test_round_trip(text: str) -> None:
    tok = _bpe_tokenizer()
    assert tok.decode(tok.encode(text)) == text


def test_digits_are_split_one_by_one() -> None:
    tok = _bpe_tokenizer()
    assert [tok.token_text(i) for i in tok.encode("265")] == ["2", "6", "5"]


def test_cache_returns_independent_lists() -> None:
    tok = _bpe_tokenizer()
    first = tok.encode("hello")
    first.append(999)
    assert tok.encode("hello") == tok.encode("hello")
    assert 999 not in tok.encode("hello")


def test_cache_can_be_disabled() -> None:
    tok = Tokenizer(vocab=_bpe_tokenizer().vocab, cache_size=0)
    assert tok.decode(tok.encode("abc")) == "abc"


def test_greedy_fallback_without_merges(tmp_path: Path) -> None:
    path = make_vocab_file(tmp_path / "vocab.json")
    tok = Tokenizer.from_files(path)
    ids = tok.encode("hello 12")
    # Longest match inside each word; "12" is cut in digits by the splitter.
    assert [tok.token_text(i) for i in ids] == ["hello", " ", "1", "2"]
    assert tok.decode(ids) == "hello 12"


def test_sentencepiece_vocabulary(tmp_path: Path) -> None:
    path = make_sentencepiece_vocab_file(tmp_path / "sp.json")
    tok = Tokenizer.from_files(path)
    assert tok.vocab.style == "sentencepiece"
    text = "the hello 12 é"
    ids = tok.encode(text)
    assert tok.decode(ids) == text
    # "▁the" is one token: spaces are real spaces once converted to bytes.
    assert tok.vocab.id_to_bytes[tok.encode(" the")[0]] == b" the"
    # Special tokens have no bytes; byte tokens <0xNN> do.
    assert 1 not in tok.vocab.id_to_bytes
    assert tok.vocab.id_to_bytes[3 + ord("A")] == b"A"


def test_style_detection() -> None:
    assert detect_style(["a", "Ġb"]) == "bytelevel"
    assert detect_style(["a", "\u2581b"]) == "sentencepiece"
    assert detect_style(["a", "b"]) == "bytelevel"


def test_unknown_bytes_are_skipped_by_greedy() -> None:
    tok = Tokenizer(vocab=Vocabulary.from_tokens({"a": 0, "b": 1}))
    assert tok.encode("aXb") == [0, 1]


def test_from_files_with_merges_and_tokenizer_json(tmp_path: Path) -> None:
    tok = _bpe_tokenizer()
    vocab_path = tmp_path / "vocab.json"
    vocab_path.write_text(json.dumps(tok.vocab.token_to_id))
    merges_path = tmp_path / "merges.txt"
    merges_path.write_text("#version: 0.2\nh e\nl l\nhe ll\nhell o\nĠ w\n")
    assert read_merges(merges_path)[0] == ("h", "e")
    loaded = Tokenizer.from_files(vocab_path, merges_path)
    assert loaded.encode("hello") == tok.encode("hello")
    # tokenizer.json alone provides both the vocabulary and the merges.
    full = tmp_path / "tokenizer.json"
    full.write_text(json.dumps({"model": {
        "vocab": tok.vocab.token_to_id,
        "merges": ["h e", ["l", "l"], "he ll", "hell o"],
    }}))
    only = Tokenizer.from_files(tmp_path / "missing.json", None, full)
    assert only.encode("hello") == tok.encode("hello")


def test_from_model_uses_only_public_path_getters(tmp_path: Path) -> None:
    path = make_vocab_file(tmp_path / "vocab.json")

    class Model:
        def get_path_to_vocab_file(self) -> str:
            return str(path)

        def encode(self, text: str) -> None:  # must never be used
            raise AssertionError("SDK encode used")

    tok = Tokenizer.from_model(Model())
    assert tok.decode(tok.encode("hello")) == "hello"


def test_default_pattern_splits_like_qwen() -> None:
    import re

    pieces = re.compile(QWEN_PATTERN).findall("Hello 265, I'm here!\n\nok")
    assert pieces == [
        "Hello", " ", "2", "6", "5", ",", " I", "'m", " here", "!\n\n", "ok",
    ]
