"""Tests for Huffman bit-level encoding."""

from __future__ import annotations

import pytest

from src.encoder import EncodeError, encode_data
from src.huffman_tree import build_tree, generate_codes


def test_encode_empty() -> None:
    payload, padding = encode_data(b"", {})
    assert payload == b""
    assert padding == 0


def test_encode_single_symbol() -> None:
    data = b"aaaa"
    codes = generate_codes(build_tree({ord("a"): 4}))
    payload, padding = encode_data(data, codes)
    assert codes[ord("a")] == "0"
    assert payload == bytes([0b00000000])
    assert padding == 4


def test_encode_uses_packed_bytes_not_ascii() -> None:
    codes = {ord("a"): "0", ord("b"): "1"}
    payload, padding = encode_data(b"ab", codes)
    assert payload == bytes([0b01000000])
    assert padding == 6
    assert payload != b"01"


def test_encode_missing_code_raises() -> None:
    with pytest.raises(EncodeError):
        encode_data(b"ab", {ord("a"): "0"})
