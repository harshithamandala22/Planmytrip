"""Bit-level Huffman decoding using BitReader and tree traversal."""

from __future__ import annotations

from src.bit_io import BitReader
from src.node import HuffmanNode


class DecodeError(ValueError):
    """Raised when a Huffman bitstream cannot be decoded consistently."""


def decode_data(
    payload: bytes,
    padding_bits: int,
    root: HuffmanNode | None,
    original_size: int,
) -> bytes:
    """Decode a packed Huffman payload into exactly ``original_size`` bytes.

    Traverses the tree bit-by-bit (``0`` → left, ``1`` → right). Padding
    bits in the final payload byte are never interpreted as data because
    decoding stops after ``original_size`` symbols.

    Empty input (``original_size == 0``) returns ``b""``.
    A single-leaf tree uses the conventional code ``"0"`` for each symbol.

    Raises:
        DecodeError: On size mismatch, premature end of stream, or an
            inconsistent tree/bitstream.
    """
    if original_size < 0:
        raise DecodeError(f"original_size must be non-negative, got {original_size}")

    if original_size == 0:
        if payload or padding_bits:
            raise DecodeError("empty original requires empty payload and zero padding")
        return b""

    if root is None:
        raise DecodeError("cannot decode non-empty data without a Huffman tree")

    # Single-symbol tree: each original byte is encoded as one "0" bit.
    if root.is_leaf:
        if root.symbol is None:
            raise DecodeError("leaf root is missing a symbol")
        reader = BitReader(payload, padding_bits)
        if reader.remaining_bits < original_size:
            raise DecodeError(
                f"bitstream too short for single-symbol decode: "
                f"need {original_size} bits, have {reader.remaining_bits}"
            )
        out = bytearray()
        for _ in range(original_size):
            bit = reader.read_bit()
            if bit != 0:
                raise DecodeError(
                    f"invalid bit in single-symbol stream: expected 0, got {bit}"
                )
            out.append(root.symbol)
        return bytes(out)

    reader = BitReader(payload, padding_bits)
    out = bytearray()
    node = root

    while len(out) < original_size:
        try:
            bit = reader.read_bit()
        except IndexError as exc:
            raise DecodeError(
                f"unexpected end of bitstream after {len(out)} of "
                f"{original_size} bytes"
            ) from exc

        if bit == 0:
            if node.left is None:
                raise DecodeError("invalid bitstream: missing left child")
            node = node.left
        else:
            if node.right is None:
                raise DecodeError("invalid bitstream: missing right child")
            node = node.right

        if node.is_leaf:
            if node.symbol is None:
                raise DecodeError("leaf node is missing a symbol")
            out.append(node.symbol)
            node = root

    if node is not root:
        # After emitting a leaf we always reset to root; leftover mid-code is an error.
        raise DecodeError("decoder ended mid-code")

    return bytes(out)
