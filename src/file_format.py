"""Custom ``.huff`` binary file format — serialize / deserialize only.

This module does **not** build Huffman trees or encode/decode payloads.
Compression and decompression pipelines belong in a later phase.

Binary layout (all multi-byte integers are big-endian):

+----------------------+
| Magic                | 4   b"HUFF"
+----------------------+
| Version              | 1   currently 1
+----------------------+
| Flags                | 1   currently 0
+----------------------+
| Original Size        | 8   uint64
+----------------------+
| Symbol Count (k)     | 2   uint16
+----------------------+
| Frequency Table      | 5×k  (symbol:uint8, frequency:uint32) each, sorted by symbol
+----------------------+
| Padding Bits         | 1   0–7 unused LSBs in final payload byte
+----------------------+
| Payload Length       | 8   uint64
+----------------------+
| CRC-32               | 4   uint32 over original uncompressed bytes
+----------------------+
| Compressed Payload   | variable  packed Huffman bitstream
+----------------------+

``struct`` formats used (explicit big-endian):
- ``>I``  — uint32
- ``>Q``  — uint64
- ``>H``  — uint16
- ``>B``  — uint8
- Frequency entry: ``>BI`` (1-byte symbol + 4-byte frequency)

CRC-32 uses ``zlib.crc32`` **only** as an integrity checksum, never for
compression.
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Union

from src.frequency import sorted_frequency_items

PathLike = Union[str, Path]

MAGIC = b"HUFF"
VERSION = 1
FLAGS = 0
UINT32_MAX = 0xFFFF_FFFF
# Cap payload/original size reads to avoid absurd allocations from malformed headers.
MAX_REASONABLE_SIZE = 1 << 40  # 1 TiB soft ceiling for metadata validation

# Fixed header prefix: magic(4) + version(1) + flags(1) + original_size(8) + k(2)
_PREFIX_FMT = ">4sBBQ H"
_PREFIX_SIZE = struct.calcsize(_PREFIX_FMT)  # 16

_FREQ_ENTRY_FMT = ">BI"
_FREQ_ENTRY_SIZE = struct.calcsize(_FREQ_ENTRY_FMT)  # 5

# padding(1) + payload_length(8) + crc32(4)
_SUFFIX_FMT = ">BQI"
_SUFFIX_SIZE = struct.calcsize(_SUFFIX_FMT)  # 13


class HuffFormatError(ValueError):
    """Raised when a ``.huff`` file is malformed or inconsistent."""


@dataclass(frozen=True)
class HuffFileData:
    """Parsed contents of a ``.huff`` file."""

    version: int
    flags: int
    original_size: int
    frequencies: dict[int, int]
    padding_bits: int
    payload_length: int
    crc32: int
    payload: bytes


def compute_crc32(data: bytes) -> int:
    """Return CRC-32 of ``data`` as an unsigned 32-bit integer.

    Uses ``zlib.crc32`` solely for integrity checking, not compression.
    """
    return zlib.crc32(data) & 0xFFFFFFFF


def verify_crc32(data: bytes, expected: int) -> None:
    """Raise ``HuffFormatError`` if CRC-32 of ``data`` does not match ``expected``."""
    actual = compute_crc32(data)
    if actual != (expected & 0xFFFFFFFF):
        raise HuffFormatError(
            f"CRC-32 mismatch: expected 0x{expected & 0xFFFFFFFF:08X}, "
            f"got 0x{actual:08X}"
        )


def _validate_frequencies(
    frequencies: dict[int, int],
    original_size: int,
) -> list[tuple[int, int]]:
    """Validate and return frequency entries sorted by symbol."""
    if len(frequencies) > 256:
        raise HuffFormatError(f"too many frequency entries: {len(frequencies)}")

    seen: set[int] = set()
    for symbol, freq in frequencies.items():
        if symbol in seen:
            raise HuffFormatError(f"duplicate symbol {symbol}")
        seen.add(symbol)
        if not isinstance(symbol, int) or not (0 <= symbol <= 255):
            raise HuffFormatError(f"symbol must be 0–255, got {symbol!r}")
        if not isinstance(freq, int) or freq <= 0:
            raise HuffFormatError(
                f"frequency for symbol {symbol} must be a positive int, got {freq!r}"
            )
        if freq > UINT32_MAX:
            raise HuffFormatError(
                f"frequency for symbol {symbol} exceeds uint32 max: {freq}"
            )

    items = sorted_frequency_items(frequencies)
    total = sum(freq for _, freq in items)

    if not items:
        if original_size != 0:
            raise HuffFormatError(
                "empty frequency table requires original_size == 0"
            )
    else:
        if total != original_size:
            raise HuffFormatError(
                f"sum of frequencies ({total}) != original_size ({original_size})"
            )
        if len(items) == 1:
            symbol, freq = items[0]
            if freq != original_size:
                raise HuffFormatError(
                    "single-symbol frequency must equal original_size"
                )

    return items


def _validate_payload_fields(
    *,
    original_size: int,
    padding_bits: int,
    payload: bytes,
    frequencies: dict[int, int],
) -> None:
    if not 0 <= padding_bits <= 7:
        raise HuffFormatError(f"padding_bits must be 0–7, got {padding_bits}")
    if original_size < 0:
        raise HuffFormatError(f"original_size must be non-negative, got {original_size}")
    if original_size > MAX_REASONABLE_SIZE:
        raise HuffFormatError(f"original_size too large: {original_size}")
    if len(payload) > MAX_REASONABLE_SIZE:
        raise HuffFormatError(f"payload too large: {len(payload)}")

    if original_size == 0:
        if frequencies:
            raise HuffFormatError("original_size 0 requires empty frequency table")
        if padding_bits != 0:
            raise HuffFormatError("empty file requires padding_bits == 0")
        if len(payload) != 0:
            raise HuffFormatError("empty file requires empty payload")
    else:
        if not frequencies:
            raise HuffFormatError("non-empty original_size requires frequencies")
        if len(payload) == 0:
            # Non-empty input always encodes at least one bit (single-symbol uses "0").
            raise HuffFormatError("non-empty original data requires non-empty payload")
        if padding_bits > 0 and len(payload) == 0:
            raise HuffFormatError("padding requires a non-empty payload")


def serialize_huff(
    *,
    frequencies: dict[int, int],
    original_size: int,
    padding_bits: int,
    payload: bytes,
    crc32: int,
    version: int = VERSION,
    flags: int = FLAGS,
) -> bytes:
    """Serialize a complete ``.huff`` file into bytes (deterministic)."""
    if version != VERSION:
        raise HuffFormatError(f"unsupported version for writing: {version}")
    if flags != FLAGS:
        raise HuffFormatError(f"unsupported flags for writing: {flags}")
    if not 0 <= crc32 <= UINT32_MAX:
        raise HuffFormatError(f"crc32 must fit in uint32, got {crc32}")

    items = _validate_frequencies(frequencies, original_size)
    _validate_payload_fields(
        original_size=original_size,
        padding_bits=padding_bits,
        payload=payload,
        frequencies=frequencies,
    )

    k = len(items)
    parts = [
        struct.pack(_PREFIX_FMT, MAGIC, version, flags, original_size, k),
    ]
    for symbol, freq in items:
        parts.append(struct.pack(_FREQ_ENTRY_FMT, symbol, freq))
    parts.append(
        struct.pack(_SUFFIX_FMT, padding_bits, len(payload), crc32 & 0xFFFFFFFF)
    )
    parts.append(payload)
    return b"".join(parts)


def write_huff_file(
    output_path: PathLike,
    *,
    frequencies: dict[int, int],
    original_size: int,
    padding_bits: int,
    payload: bytes,
    crc32: int,
    version: int = VERSION,
    flags: int = FLAGS,
) -> None:
    """Write a ``.huff`` file to ``output_path``."""
    data = serialize_huff(
        frequencies=frequencies,
        original_size=original_size,
        padding_bits=padding_bits,
        payload=payload,
        crc32=crc32,
        version=version,
        flags=flags,
    )
    path = Path(output_path)
    path.write_bytes(data)


def deserialize_huff(data: bytes) -> HuffFileData:
    """Parse and validate a complete ``.huff`` byte buffer."""
    if len(data) < _PREFIX_SIZE:
        raise HuffFormatError("truncated header: file too small")

    magic, version, flags, original_size, k = struct.unpack(
        _PREFIX_FMT, data[:_PREFIX_SIZE]
    )
    offset = _PREFIX_SIZE

    if magic != MAGIC:
        raise HuffFormatError(f"invalid magic: expected {MAGIC!r}, got {magic!r}")
    if version != VERSION:
        raise HuffFormatError(f"unsupported version: {version}")
    if flags != FLAGS:
        raise HuffFormatError(f"unsupported flags: {flags}")
    if not 0 <= k <= 256:
        raise HuffFormatError(f"invalid symbol count k: {k}")
    if original_size < 0 or original_size > MAX_REASONABLE_SIZE:
        raise HuffFormatError(f"invalid original_size: {original_size}")

    freq_bytes_needed = k * _FREQ_ENTRY_SIZE
    if len(data) < offset + freq_bytes_needed + _SUFFIX_SIZE:
        raise HuffFormatError("truncated header or frequency table")

    frequencies: dict[int, int] = {}
    for _ in range(k):
        symbol, freq = struct.unpack(
            _FREQ_ENTRY_FMT, data[offset : offset + _FREQ_ENTRY_SIZE]
        )
        offset += _FREQ_ENTRY_SIZE
        if symbol in frequencies:
            raise HuffFormatError(f"duplicate symbol in frequency table: {symbol}")
        if not (0 <= symbol <= 255):
            raise HuffFormatError(f"invalid symbol: {symbol}")
        if freq <= 0 or freq > UINT32_MAX:
            raise HuffFormatError(f"invalid frequency for symbol {symbol}: {freq}")
        frequencies[symbol] = freq

    # Enforce sorted-by-symbol order in the file.
    symbols = list(frequencies.keys())
    if symbols != sorted(symbols):
        raise HuffFormatError("frequency table must be sorted by ascending symbol")

    padding_bits, payload_length, crc32 = struct.unpack(
        _SUFFIX_FMT, data[offset : offset + _SUFFIX_SIZE]
    )
    offset += _SUFFIX_SIZE

    if not 0 <= padding_bits <= 7:
        raise HuffFormatError(f"invalid padding_bits: {padding_bits}")
    if payload_length > MAX_REASONABLE_SIZE:
        raise HuffFormatError(f"payload_length too large: {payload_length}")

    remaining = len(data) - offset
    if remaining != payload_length:
        raise HuffFormatError(
            f"payload length mismatch: header says {payload_length}, "
            f"file has {remaining} trailing bytes"
        )

    payload = data[offset : offset + payload_length]

    try:
        _validate_frequencies(frequencies, original_size)
        _validate_payload_fields(
            original_size=original_size,
            padding_bits=padding_bits,
            payload=payload,
            frequencies=frequencies,
        )
    except HuffFormatError:
        raise
    except ValueError as exc:
        raise HuffFormatError(str(exc)) from exc

    return HuffFileData(
        version=version,
        flags=flags,
        original_size=original_size,
        frequencies=frequencies,
        padding_bits=padding_bits,
        payload_length=payload_length,
        crc32=crc32,
        payload=payload,
    )


def read_huff_file(input_path: PathLike) -> HuffFileData:
    """Read and validate a ``.huff`` file from disk."""
    path = Path(input_path)
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise HuffFormatError(f"cannot read file: {path}") from exc
    return deserialize_huff(data)
