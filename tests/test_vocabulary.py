"""Tests of the vocabulary helpers."""

import json
from pathlib import Path

import pytest

from src.vocabulary import Vocabulary, VocabularyError, bytes_to_unicode


def test_byte_mapping_is_a_bijection() -> None:
    mapping = bytes_to_unicode()
    assert len(mapping) == 256
    assert len(set(mapping.values())) == 256
    assert mapping[ord("A")] == "A"
    assert mapping[ord(" ")] == "Ġ"


def test_tokens_are_converted_to_bytes() -> None:
    vocab = Vocabulary.from_tokens({"Ġhello": 1, "<|endoftext|>": 2, "5": 3})
    assert vocab.id_to_bytes[1] == b" hello"
    assert 2 not in vocab.id_to_bytes
    assert vocab.bytes_to_id[b"5"] == 3
    assert vocab.numeric_ids.tolist() == [3]


def test_string_and_terminator_sets() -> None:
    vocab = Vocabulary.from_tokens({"a": 1, '"': 2, "b\\": 3, 'x"': 4, ",": 5})
    # A backslash is allowed in a string value (regular expressions need
    # it): json escapes it when the result file is written.
    assert vocab.string_safe_ids.tolist() == [1, 3, 5]
    assert sorted(vocab.string_end_ids.tolist()) == [2, 4]
    assert vocab.string_end_prefix[4] == b"x"
    assert vocab.terminator_ids.tolist() == [5]


def test_control_characters_are_not_allowed_in_strings() -> None:
    newline = bytes_to_unicode()[ord("\n")]
    vocab = Vocabulary.from_tokens({"a": 1, newline: 2, "a" + newline: 3})
    assert vocab.string_safe_ids.tolist() == [1]


def test_numeric_candidates() -> None:
    vocab = Vocabulary.from_tokens({"1": 1, ".": 2, "-": 3, "a1": 4, "12": 5})
    assert vocab.numeric_candidates == [
        (1, "1"), (2, "."), (3, "-"), (5, "12")
    ]


def test_missing_and_invalid_files(tmp_path: Path) -> None:
    with pytest.raises(VocabularyError):
        Vocabulary.from_file(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(VocabularyError):
        Vocabulary.from_file(bad)
    good = tmp_path / "good.json"
    good.write_text(json.dumps({"a": 0}), encoding="utf-8")
    assert Vocabulary.from_file(good).bytes_to_id == {b"a": 0}
