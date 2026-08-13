"""Property-style deterministic round-trip tests (no third-party libs)."""

from __future__ import annotations

import random

import pytest

from src.compressor import compress, decompress


def _round_trip(tmp_path, data: bytes) -> None:
    src = tmp_path / "in.bin"
    huff = tmp_path / "out.huff"
    out = tmp_path / "restored.bin"
    src.write_bytes(data)
    compress(src, huff)
    decompress(huff, out)
    assert out.read_bytes() == data


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"\x00",
        b"\xff",
        b"A",
        b"Z" * 1,
        b"Z" * 8,
        b"Z" * 9,
        b"Z" * 1000,
        b"AB" * 500,
        bytes(range(256)),
        bytes(range(256)) * 4,
        bytes((i % 256 for i in range(4096))),
        b"the quick brown fox jumps over the lazy dog\n" * 50,
        bytes([0, 255] * 200),
    ],
    ids=[
        "empty",
        "null_byte",
        "0xff",
        "single_A",
        "one_Z",
        "eight_Z",
        "nine_Z",
        "thousand_Z",
        "alternating_AB",
        "seq_0_255",
        "seq_0_255_x4",
        "sequential_mod",
        "english_lines",
        "alt_00_ff",
    ],
)
def test_property_round_trip(tmp_path, data: bytes) -> None:
    _round_trip(tmp_path, data)


def test_pseudo_random_distributions(tmp_path) -> None:
    for seed in (0, 1, 42, 99, 12345):
        case = tmp_path / f"s{seed}"
        case.mkdir()
        rng = random.Random(seed)
        data = bytes(rng.getrandbits(8) for _ in range(2048))
        _round_trip(case, data)


def test_mixed_skewed_distribution(tmp_path) -> None:
    # Highly skewed: many spaces, few rare symbols.
    data = b" " * 800 + b"e" * 100 + b"t" * 50 + b"xqz!" * 5
    _round_trip(tmp_path, data)


def test_boundary_frequencies_one_and_many(tmp_path) -> None:
    # One symbol appears once; another dominates.
    data = b"a" * 999 + b"b"
    _round_trip(tmp_path, data)
