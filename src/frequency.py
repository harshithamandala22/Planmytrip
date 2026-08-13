"""Byte-frequency analysis for Huffman coding."""

from __future__ import annotations


def count_frequencies(data: bytes) -> dict[int, int]:
    """Count occurrences of each byte value in ``data``.

    Reads the input as raw bytes so UTF-8 text and arbitrary binary-safe
    text files are handled uniformly. Returns a mapping from byte value
    ``(0–255)`` to a positive frequency. Bytes that never appear are omitted.

    Args:
        data: Input file contents as bytes.

    Returns:
        Dictionary of ``{byte_value: frequency}`` for every byte that
        appears at least once. Empty input yields an empty dict.
    """
    frequencies: dict[int, int] = {}
    for byte in data:
        frequencies[byte] = frequencies.get(byte, 0) + 1
    return frequencies


def sorted_frequency_items(frequencies: dict[int, int]) -> list[tuple[int, int]]:
    """Return ``(symbol, frequency)`` pairs sorted by symbol ascending.

    Used when writing frequency metadata into the compressed file format
    so the header layout is deterministic and easy to inspect.
    """
    return sorted(frequencies.items(), key=lambda item: item[0])
