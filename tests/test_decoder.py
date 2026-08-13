"""Tests for Huffman bit-level decoding."""

from __future__ import annotations

import pytest

from src.decoder import DecodeError, decode_data
from src.encoder import encode_data
from src.huffman_tree import build_tree, generate_codes


def test_decode_empty() -> None:
    assert decode_data(b"", 0, None, 0) == b""


def test_decode_single_symbol() -> None:
    data = b"zzzzz"
    freqs = {ord("z"): 5}
    root = build_tree(freqs)
    codes = generate_codes(root)
    payload, padding = encode_data(data, codes)
    assert decode_data(payload, padding, root, len(data)) == data


def test_decode_round_trip_multi() -> None:
    data = b"abracadabra"
    freqs: dict[int, int] = {}
    for b in data:
        freqs[b] = freqs.get(b, 0) + 1
    root = build_tree(freqs)
    codes = generate_codes(root)
    payload, padding = encode_data(data, codes)
    assert decode_data(payload, padding, root, len(data)) == data


def test_decode_size_mismatch_premature_end() -> None:
    root = build_tree({ord("a"): 1, ord("b"): 1})
    with pytest.raises(DecodeError, match="end of bitstream|too short"):
        decode_data(b"\x00", 7, root, 100)


def test_decode_rejects_nonempty_without_tree() -> None:
    with pytest.raises(DecodeError):
        decode_data(b"\x00", 0, None, 1)
