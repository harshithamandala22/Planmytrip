"""Bit-level Huffman encoding using BitWriter.

This module does not build trees or write ``.huff`` files. It only packs
Huffman code bits into a binary payload.
"""

from __future__ import annotations

from src.bit_io import BitWriter


class EncodeError(ValueError):
    """Raised when encoding fails due to missing or invalid codes."""


def encode_data(data: bytes, codes: dict[int, str]) -> tuple[bytes, int]:
    """Encode ``data`` with Huffman ``codes`` into packed bytes.

    Writes each symbol's code through ``BitWriter`` incrementally — no
    giant bit-string is materialised in memory.

    Args:
        data: Original uncompressed bytes.
        codes: Mapping from byte value to a ``'0'``/``'1'`` Huffman code.

    Returns:
        ``(payload, padding_bits)`` where ``payload`` is packed binary
        and ``padding_bits`` is the number of unused LSBs in the last byte.

    Raises:
        EncodeError: If a byte in ``data`` has no code, or ``codes`` is
            empty while ``data`` is non-empty.
    """
    if not data:
        return b"", 0

    if not codes:
        raise EncodeError("cannot encode non-empty data with an empty code table")

    writer = BitWriter()
    for byte in data:
        try:
            code = codes[byte]
        except KeyError as exc:
            raise EncodeError(f"no Huffman code for byte value {byte}") from exc
        writer.write_bits(code)

    return writer.finalize()
