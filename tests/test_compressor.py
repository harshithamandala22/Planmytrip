"""Round-trip and pipeline tests for compress / decompress."""

from __future__ import annotations

import os
import random
import struct

import pytest

from src.compressor import (
    CompressionError,
    DecompressionError,
    compress,
    decompress,
)
from src.file_format import read_huff_file


def _round_trip(tmp_path, data: bytes):
    src = tmp_path / "input.bin"
    huff = tmp_path / "out.huff"
    restored = tmp_path / "restored.bin"
    src.write_bytes(data)
    stats = compress(str(src), str(huff))
    dstats = decompress(str(huff), str(restored))
    assert restored.read_bytes() == data
    assert stats.original_size == len(data)
    assert dstats.decompressed_size == len(data)
    assert dstats.verified_crc is True
    assert stats.compressed_size == huff.stat().st_size
    return stats, dstats


def test_empty_file(tmp_path) -> None:
    stats, _ = _round_trip(tmp_path, b"")
    assert stats.unique_symbols == 0
    assert stats.compression_ratio is None
    assert stats.space_savings_percent is None


def test_one_byte_file(tmp_path) -> None:
    _round_trip(tmp_path, b"Q")


def test_single_repeated_symbol(tmp_path) -> None:
    _round_trip(tmp_path, b"x" * 200)


def test_two_symbols(tmp_path) -> None:
    _round_trip(tmp_path, b"ababababab")


def test_normal_english_text(tmp_path) -> None:
    text = (
        b"The quick brown fox jumps over the lazy dog. "
        b"Pack my box with five dozen liquor jugs."
    )
    stats, _ = _round_trip(tmp_path, text)
    assert stats.unique_symbols == len(set(text))


def test_highly_repetitive(tmp_path) -> None:
    stats, _ = _round_trip(tmp_path, b"A" * 5000 + b"B" * 100)
    # Repetitive data should usually beat the header overhead at this size.
    assert stats.compressed_size < stats.original_size


def test_punctuation(tmp_path) -> None:
    _round_trip(tmp_path, b"Hello, world! #1 @test... (yes?)")


def test_spaces_and_newlines(tmp_path) -> None:
    _round_trip(tmp_path, b"line one\nline two\r\n\tindented  spaces")


def test_utf8_text(tmp_path) -> None:
    _round_trip(tmp_path, "café résumé 日本語 🚀".encode("utf-8"))


def test_random_bytes(tmp_path) -> None:
    rng = random.Random(123)
    data = bytes(rng.getrandbits(8) for _ in range(2048))
    stats, _ = _round_trip(tmp_path, data)
    # High-entropy data may expand once header is included — report honestly.
    assert stats.compressed_size == (tmp_path / "out.huff").stat().st_size


def test_large_generated_input(tmp_path) -> None:
    data = (b"lorem ipsum dolor sit amet " * 4000)
    _round_trip(tmp_path, data)


def test_all_256_byte_values(tmp_path) -> None:
    data = bytes(range(256)) * 3
    stats, _ = _round_trip(tmp_path, data)
    assert stats.unique_symbols == 256


def test_equal_frequency_symbols(tmp_path) -> None:
    data = b"XYZ" * 100  # equal counts
    _round_trip(tmp_path, data)


def test_missing_input_raises(tmp_path) -> None:
    with pytest.raises(CompressionError, match="cannot read"):
        compress(str(tmp_path / "missing.txt"), str(tmp_path / "out.huff"))


def test_corrupted_payload_rejected(tmp_path) -> None:
    src = tmp_path / "in.bin"
    huff = tmp_path / "x.huff"
    out = tmp_path / "out.bin"
    src.write_bytes(b"hello world hello")
    compress(str(src), str(huff))

    raw = bytearray(huff.read_bytes())
    raw[-1] ^= 0xFF
    huff.write_bytes(bytes(raw))

    with pytest.raises(DecompressionError):
        decompress(str(huff), str(out))
    assert not out.exists()


def test_corrupted_crc_rejected(tmp_path) -> None:
    src = tmp_path / "in.bin"
    huff = tmp_path / "x.huff"
    out = tmp_path / "out.bin"
    src.write_bytes(b"crc test payload")
    compress(str(src), str(huff))

    meta = read_huff_file(huff)
    # Rewrite with wrong CRC but same payload using low-level patch of last CRC field.
    raw = bytearray(huff.read_bytes())
    # CRC is 4 bytes immediately before payload.
    crc_start = len(raw) - meta.payload_length - 4
    raw[crc_start : crc_start + 4] = struct.pack(">I", meta.crc32 ^ 0xFFFFFFFF)
    huff.write_bytes(bytes(raw))

    with pytest.raises(DecompressionError, match="CRC-32"):
        decompress(str(huff), str(out))
    assert not out.exists()


def test_truncated_huff_rejected(tmp_path) -> None:
    src = tmp_path / "in.bin"
    huff = tmp_path / "x.huff"
    out = tmp_path / "out.bin"
    src.write_bytes(b"truncate me")
    compress(str(src), str(huff))
    huff.write_bytes(huff.read_bytes()[:20])
    with pytest.raises(DecompressionError, match="invalid"):
        decompress(str(huff), str(out))


def test_malformed_frequency_rejected(tmp_path) -> None:
    # Hand-craft bad magic / tiny file
    bad = tmp_path / "bad.huff"
    bad.write_bytes(b"NOTHUFF")
    with pytest.raises(DecompressionError, match="invalid"):
        decompress(str(bad), str(tmp_path / "out.bin"))


def test_stats_include_full_file_size(tmp_path) -> None:
    data = b"aaabbc"
    src = tmp_path / "in.bin"
    huff = tmp_path / "out.huff"
    src.write_bytes(data)
    stats = compress(str(src), str(huff))
    assert stats.compressed_size == os.path.getsize(huff)
    assert stats.compressed_size > len(read_huff_file(huff).payload)
    if stats.compression_ratio is not None:
        assert stats.compression_ratio == stats.compressed_size / stats.original_size


def test_deterministic_identical_huff_bytes(tmp_path) -> None:
    data = b"deterministic payload 123\n" * 20
    src = tmp_path / "in.bin"
    a = tmp_path / "a.huff"
    b = tmp_path / "b.huff"
    src.write_bytes(data)
    compress(src, a)
    compress(src, b)
    assert a.read_bytes() == b.read_bytes()


def test_truncated_payload_rejected(tmp_path) -> None:
    src = tmp_path / "in.bin"
    huff = tmp_path / "x.huff"
    out = tmp_path / "out.bin"
    src.write_bytes(b"payload truncation check")
    compress(src, huff)
    meta = read_huff_file(huff)
    raw = bytearray(huff.read_bytes())
    # Drop the last payload byte but keep the declared payload_length → mismatch.
    assert meta.payload_length >= 1
    truncated = bytes(raw[:-1])
    huff.write_bytes(truncated)
    with pytest.raises(DecompressionError):
        decompress(str(huff), str(out))
    assert not out.exists()


def test_padding_bits_zero_through_seven_round_trip(tmp_path) -> None:
    """Each padding value 0..7 appears for some input length under Huffman."""
    seen: set[int] = set()
    for n in range(1, 64):
        data = b"A" * n  # single-symbol → n zero-bits → padding = (8 - n%8) % 8
        src = tmp_path / f"in{n}.bin"
        huff = tmp_path / f"out{n}.huff"
        out = tmp_path / f"rest{n}.bin"
        src.write_bytes(data)
        compress(src, huff)
        meta = read_huff_file(huff)
        seen.add(meta.padding_bits)
        decompress(huff, out)
        assert out.read_bytes() == data
    assert seen == set(range(8))
