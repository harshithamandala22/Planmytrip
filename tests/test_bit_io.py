"""Tests for MSB-first bit packing and unpacking."""

from __future__ import annotations

import random

import pytest

from src.bit_io import BitReader, BitWriter
from src.huffman_tree import build_tree, generate_codes


def pack(bits: str) -> tuple[bytes, int]:
    writer = BitWriter()
    writer.write_bits(bits)
    return writer.finalize()


def unpack(payload: bytes, padding_bits: int, count: int | None = None) -> str:
    reader = BitReader(payload, padding_bits)
    n = reader.remaining_bits if count is None else count
    return reader.read_bits(n)


def test_empty_bit_sequence() -> None:
    payload, padding = pack("")
    assert payload == b""
    assert padding == 0
    reader = BitReader(payload, padding)
    assert reader.remaining_bits == 0


def test_one_bit_zero() -> None:
    payload, padding = pack("0")
    assert payload == bytes([0b00000000])
    assert padding == 7
    assert unpack(payload, padding) == "0"


def test_one_bit_one() -> None:
    payload, padding = pack("1")
    assert payload == bytes([0b10000000])
    assert padding == 7
    assert unpack(payload, padding) == "1"


def test_exactly_eight_bits() -> None:
    bits = "10110010"
    payload, padding = pack(bits)
    assert payload == bytes([0b10110010])
    assert padding == 0
    assert unpack(payload, padding) == bits


def test_nine_bits() -> None:
    bits = "101100101"
    payload, padding = pack(bits)
    assert payload == bytes([0b10110010, 0b10000000])
    assert padding == 7
    assert unpack(payload, padding) == bits


def test_multiple_complete_bytes() -> None:
    bits = "1111000010100101"
    payload, padding = pack(bits)
    assert payload == bytes([0b11110000, 0b10100101])
    assert padding == 0
    assert unpack(payload, padding) == bits


def test_final_partial_byte() -> None:
    bits = "1011001"
    payload, padding = pack(bits)
    assert payload == bytes([0b10110010])
    assert padding == 1
    assert unpack(payload, padding) == bits


def test_all_zeros() -> None:
    bits = "00000000000"
    payload, padding = pack(bits)
    assert payload == bytes([0b00000000, 0b00000000])
    assert padding == 5
    assert unpack(payload, padding) == bits


def test_all_ones() -> None:
    bits = "111111111"
    payload, padding = pack(bits)
    assert payload == bytes([0b11111111, 0b10000000])
    assert padding == 7
    assert unpack(payload, padding) == bits


def test_alternating_bits() -> None:
    bits = "010101010101"
    payload, padding = pack(bits)
    assert payload == bytes([0b01010101, 0b01010000])
    assert padding == 4
    assert unpack(payload, padding) == bits


def test_long_random_bit_sequence() -> None:
    rng = random.Random(42)
    bits = "".join(rng.choice("01") for _ in range(1000))
    payload, padding = pack(bits)
    assert len(payload) == (1000 + 7) // 8
    assert padding == (8 - (1000 % 8)) % 8
    assert unpack(payload, padding) == bits


def test_write_bit_repeatedly() -> None:
    writer = BitWriter()
    for bit in (1, 0, 1, 1, 0, 0, 1, 0):
        writer.write_bit(bit)
    payload, padding = writer.finalize()
    assert payload == bytes([0b10110010])
    assert padding == 0


def test_write_bits() -> None:
    writer = BitWriter()
    writer.write_bits("10110010")
    payload, padding = writer.finalize()
    assert payload == bytes([0b10110010])
    assert padding == 0


def test_multiple_write_bits_calls() -> None:
    writer = BitWriter()
    writer.write_bits("1011")
    writer.write_bits("001")
    payload, padding = writer.finalize()
    assert payload == bytes([0b10110010])
    assert padding == 1
    assert unpack(payload, padding) == "1011001"


def test_reader_writer_round_trip() -> None:
    bits = "101100101011"
    payload, padding = pack(bits)
    assert unpack(payload, padding) == bits
    assert payload != bits.encode("ascii")
    assert all(isinstance(b, int) for b in payload)


def test_padding_count_correctness() -> None:
    for n in range(0, 17):
        bits = "1" * n
        payload, padding = pack(bits)
        if n == 0:
            assert padding == 0
            assert payload == b""
        else:
            assert padding == (8 - (n % 8)) % 8
            assert len(payload) == (n + 7) // 8


def test_padding_values_zero_through_seven() -> None:
    for valid_bits in range(1, 9):
        bits = "1" * valid_bits
        payload, padding = pack(bits)
        assert padding == (8 - valid_bits) % 8
        assert unpack(payload, padding) == bits
    assert pack("") == (b"", 0)


def test_invalid_bit_values() -> None:
    writer = BitWriter()
    with pytest.raises(ValueError):
        writer.write_bit(-1)
    with pytest.raises(ValueError):
        writer.write_bit(2)
    with pytest.raises(ValueError):
        writer.write_bits("02")


def test_reading_beyond_valid_bits() -> None:
    payload, padding = pack("101")
    reader = BitReader(payload, padding)
    reader.read_bits(3)
    with pytest.raises(IndexError, match="beyond"):
        reader.read_bit()
    with pytest.raises(IndexError, match="beyond"):
        BitReader(payload, padding).read_bits(4)


def test_empty_reader_behavior() -> None:
    reader = BitReader(b"", 0)
    assert reader.remaining_bits == 0
    with pytest.raises(IndexError, match="beyond"):
        reader.read_bit()


def test_packed_byte_values_are_real_bytes() -> None:
    bits = "10110010"
    payload, padding = pack(bits)
    assert payload == bytes([0b10110010])
    assert payload == b"\xb2"
    assert payload != b"10110010"


def test_repeated_finalize_is_idempotent() -> None:
    writer = BitWriter()
    writer.write_bits("1011001")
    first = writer.finalize()
    second = writer.finalize()
    assert first == second
    assert first == (bytes([0b10110010]), 1)


def test_write_after_finalize_raises() -> None:
    writer = BitWriter()
    writer.write_bits("1")
    writer.finalize()
    with pytest.raises(RuntimeError):
        writer.write_bit(0)


def test_invalid_padding_rejected() -> None:
    with pytest.raises(ValueError):
        BitReader(b"\x00", 8)
    with pytest.raises(ValueError):
        BitReader(b"", 1)


def test_huffman_codes_round_trip_through_bit_io() -> None:
    freqs = {
        ord("a"): 5,
        ord("b"): 2,
        ord("c"): 1,
        ord("d"): 3,
        ord(" "): 8,
    }
    codes = generate_codes(build_tree(freqs))
    message = b"a bad cab"
    bits = "".join(codes[byte] for byte in message)

    writer = BitWriter()
    writer.write_bits(bits)
    payload, padding = writer.finalize()

    assert payload != bits.encode("ascii")
    recovered = unpack(payload, padding)
    assert recovered == bits

    # Decode symbols from recovered bits using the same prefix-free codes.
    inverse = {code: symbol for symbol, code in codes.items()}
    decoded: list[int] = []
    i = 0
    while i < len(recovered):
        matched = False
        for length in range(1, len(recovered) - i + 1):
            fragment = recovered[i : i + length]
            if fragment in inverse:
                decoded.append(inverse[fragment])
                i += length
                matched = True
                break
        assert matched
    assert bytes(decoded) == message
