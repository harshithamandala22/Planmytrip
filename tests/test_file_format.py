"""Tests for the custom .huff file format."""

from __future__ import annotations

import struct

import pytest

from src.file_format import (
    FLAGS,
    MAGIC,
    VERSION,
    HuffFileData,
    HuffFormatError,
    compute_crc32,
    deserialize_huff,
    read_huff_file,
    serialize_huff,
    verify_crc32,
    write_huff_file,
)


def _sample(
    *,
    frequencies: dict[int, int] | None = None,
    original_size: int | None = None,
    padding_bits: int = 0,
    payload: bytes = b"\xb2",
    crc32: int | None = None,
) -> dict:
    if frequencies is None:
        frequencies = {ord("a"): 1}
    if original_size is None:
        original_size = sum(frequencies.values()) if frequencies else 0
    if crc32 is None:
        # Placeholder CRC for format tests; Phase 7 will use real original bytes.
        crc32 = compute_crc32(b"a" * original_size) if original_size else compute_crc32(b"")
    if original_size == 0:
        payload = b""
        padding_bits = 0
        frequencies = {}
        crc32 = compute_crc32(b"")
    return {
        "frequencies": frequencies,
        "original_size": original_size,
        "padding_bits": padding_bits,
        "payload": payload,
        "crc32": crc32,
    }


def test_round_trip_tmp_path(tmp_path) -> None:
    freqs = {ord("a"): 5, ord("b"): 2, ord(" "): 8}
    original = b"a" * 5 + b"b" * 2 + b" " * 8
    payload = b"\x12\x34\x56"
    kwargs = dict(
        frequencies=freqs,
        original_size=len(original),
        padding_bits=2,
        payload=payload,
        crc32=compute_crc32(original),
    )
    path = tmp_path / "sample.huff"
    write_huff_file(path, **kwargs)
    loaded = read_huff_file(path)

    assert isinstance(loaded, HuffFileData)
    assert loaded.version == VERSION
    assert loaded.flags == FLAGS
    assert loaded.original_size == len(original)
    assert loaded.frequencies == freqs
    assert loaded.padding_bits == 2
    assert loaded.payload_length == len(payload)
    assert loaded.payload == payload
    assert loaded.crc32 == compute_crc32(original)


def test_empty_file_round_trip(tmp_path) -> None:
    path = tmp_path / "empty.huff"
    write_huff_file(
        path,
        frequencies={},
        original_size=0,
        padding_bits=0,
        payload=b"",
        crc32=compute_crc32(b""),
    )
    loaded = read_huff_file(path)
    assert loaded.frequencies == {}
    assert loaded.original_size == 0
    assert loaded.padding_bits == 0
    assert loaded.payload_length == 0
    assert loaded.payload == b""
    assert loaded.crc32 == compute_crc32(b"")


def test_single_symbol_metadata(tmp_path) -> None:
    original = b"xxxxx"
    path = tmp_path / "one.huff"
    write_huff_file(
        path,
        frequencies={ord("x"): 5},
        original_size=5,
        padding_bits=3,
        payload=b"\xf8",  # five "1" bits would be different; placeholder packed byte
        crc32=compute_crc32(original),
    )
    loaded = read_huff_file(path)
    assert loaded.frequencies == {ord("x"): 5}
    assert loaded.original_size == 5
    assert loaded.padding_bits == 3


def test_frequency_table_sorted_in_file() -> None:
    # Insert out of order; serialization must sort by symbol.
    data = serialize_huff(
        frequencies={ord("z"): 1, ord("a"): 2, ord("m"): 3},
        original_size=6,
        padding_bits=0,
        payload=b"\xff",
        crc32=1,
    )
    # After 16-byte prefix, first frequency entry symbol must be 'a'
    assert data[16] == ord("a")
    assert data[21] == ord("m")
    assert data[26] == ord("z")


def test_determinism_identical_bytes() -> None:
    kwargs = _sample(
        frequencies={10: 1, 20: 2, 30: 3},
        padding_bits=1,
        payload=b"\xab\xcd",
    )
    assert serialize_huff(**kwargs) == serialize_huff(**kwargs)


def test_crc32_verify_success_and_failure() -> None:
    data = b"hello"
    crc = compute_crc32(data)
    verify_crc32(data, crc)
    with pytest.raises(HuffFormatError, match="CRC-32 mismatch"):
        verify_crc32(data, crc ^ 0xFFFFFFFF)


def test_bad_magic() -> None:
    good = serialize_huff(**_sample())
    bad = b"XXXX" + good[4:]
    with pytest.raises(HuffFormatError, match="magic"):
        deserialize_huff(bad)


def test_unsupported_version() -> None:
    good = serialize_huff(**_sample())
    bad = good[:4] + bytes([99]) + good[5:]
    with pytest.raises(HuffFormatError, match="version"):
        deserialize_huff(bad)


def test_unsupported_flags() -> None:
    good = serialize_huff(**_sample())
    bad = good[:5] + bytes([1]) + good[6:]
    with pytest.raises(HuffFormatError, match="flags"):
        deserialize_huff(bad)


def test_truncated_header() -> None:
    with pytest.raises(HuffFormatError, match="truncated|too small"):
        deserialize_huff(b"HUFF")


def test_truncated_frequency_table() -> None:
    # Valid prefix claiming k=2 but stop before full entries.
    prefix = struct.pack(">4sBBQ H", MAGIC, VERSION, FLAGS, 3, 2)
    with pytest.raises(HuffFormatError, match="truncated"):
        deserialize_huff(prefix + b"\x00\x00\x00\x00\x01")  # only one partial entry


def test_duplicate_symbols() -> None:
    # Manually craft duplicate symbol entries.
    body = struct.pack(">4sBBQ H", MAGIC, VERSION, FLAGS, 2, 2)
    body += struct.pack(">BI", 65, 1)
    body += struct.pack(">BI", 65, 1)  # duplicate
    body += struct.pack(">BQI", 0, 1, 0)
    body += b"\x00"
    with pytest.raises(HuffFormatError, match="duplicate"):
        deserialize_huff(body)


def test_invalid_frequency_zero_on_write() -> None:
    with pytest.raises(HuffFormatError):
        serialize_huff(
            frequencies={ord("a"): 0},
            original_size=0,
            padding_bits=0,
            payload=b"",
            crc32=0,
        )


def test_invalid_padding() -> None:
    with pytest.raises(HuffFormatError, match="padding"):
        serialize_huff(
            frequencies={ord("a"): 1},
            original_size=1,
            padding_bits=8,
            payload=b"\x80",
            crc32=0,
        )


def test_incorrect_payload_length_trailing_bytes() -> None:
    good = serialize_huff(**_sample(payload=b"\xaa"))
    with pytest.raises(HuffFormatError, match="payload length mismatch|trailing"):
        deserialize_huff(good + b"\x00")


def test_malformed_empty_file_metadata() -> None:
    # k=0 but original_size != 0
    body = struct.pack(">4sBBQ H", MAGIC, VERSION, FLAGS, 5, 0)
    body += struct.pack(">BQI", 0, 0, compute_crc32(b""))
    with pytest.raises(HuffFormatError):
        deserialize_huff(body)


def test_frequency_sum_mismatch() -> None:
    with pytest.raises(HuffFormatError, match="sum of frequencies"):
        serialize_huff(
            frequencies={ord("a"): 2},
            original_size=5,
            padding_bits=0,
            payload=b"\xc0",
            crc32=0,
        )


def test_uint32_frequency_overflow() -> None:
    with pytest.raises(HuffFormatError, match="uint32"):
        serialize_huff(
            frequencies={ord("a"): 0x1_0000_0000},
            original_size=0x1_0000_0000,
            padding_bits=0,
            payload=b"\x80",
            crc32=0,
        )


def test_header_field_layout_example() -> None:
    """Document/verify a concrete header for inspection."""
    original = b"ab"
    freqs = {ord("a"): 1, ord("b"): 1}
    payload = bytes([0b01000000])  # illustrative
    raw = serialize_huff(
        frequencies=freqs,
        original_size=2,
        padding_bits=6,
        payload=payload,
        crc32=compute_crc32(original),
    )
    assert raw[:4] == b"HUFF"
    assert raw[4] == 1
    assert raw[5] == 0
    assert struct.unpack(">Q", raw[6:14])[0] == 2
    assert struct.unpack(">H", raw[14:16])[0] == 2
    # Frequency entries start at offset 16
    assert raw[16] == ord("a")
    assert struct.unpack(">I", raw[17:21])[0] == 1
    assert raw[21] == ord("b")
    assert struct.unpack(">I", raw[22:26])[0] == 1
    assert raw[26] == 6  # padding
    assert struct.unpack(">Q", raw[27:35])[0] == 1  # payload length
    crc = struct.unpack(">I", raw[35:39])[0]
    assert crc == compute_crc32(original)
    assert raw[39:] == payload
