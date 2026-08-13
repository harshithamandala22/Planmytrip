"""MSB-first bit packing for Huffman bitstreams.

Bits are packed into real bytes — never stored as ASCII ``'0'``/``'1'``.
The first bit written occupies the most-significant bit of a byte
(bit 7). Unused bits in a final partial byte are zero-padded on the
right (least-significant positions).
"""

from __future__ import annotations


class BitWriter:
    """Pack individual bits into bytes, MSB-first.

    Call ``write_bit`` / ``write_bits`` any number of times, then
    ``finalize()`` to obtain ``(payload, padding_bits)``.

    ``finalize()`` may be called more than once; later calls return the
    same result and do not drop pending bits. Writing after finalize
    raises ``RuntimeError``.
    """

    def __init__(self) -> None:
        self._bytes: list[int] = []
        self._current = 0
        self._bits_in_current = 0
        self._finalized: tuple[bytes, int] | None = None

    def write_bit(self, bit: int) -> None:
        """Append a single bit (``0`` or ``1``)."""
        if self._finalized is not None:
            raise RuntimeError("cannot write to a finalized BitWriter")
        if bit not in (0, 1):
            raise ValueError(f"bit must be 0 or 1, got {bit!r}")

        self._current = (self._current << 1) | bit
        self._bits_in_current += 1
        if self._bits_in_current == 8:
            self._bytes.append(self._current)
            self._current = 0
            self._bits_in_current = 0

    def write_bits(self, bits: str) -> None:
        """Append a string of ``'0'`` and ``'1'`` characters as bits."""
        for ch in bits:
            if ch not in ("0", "1"):
                raise ValueError(f"bits must contain only '0' and '1', got {ch!r}")
            self.write_bit(int(ch))

    def finalize(self) -> tuple[bytes, int]:
        """Flush pending bits and return ``(packed_bytes, padding_bits)``.

        Padding bits are the unused least-significant bits in the last
        byte (``0`` when the bit count is a multiple of 8, including
        the empty-bitstream case).
        """
        if self._finalized is not None:
            return self._finalized

        padding_bits = 0
        if self._bits_in_current > 0:
            padding_bits = 8 - self._bits_in_current
            self._bytes.append(self._current << padding_bits)
            self._current = 0
            self._bits_in_current = 0

        self._finalized = (bytes(self._bytes), padding_bits)
        return self._finalized


class BitReader:
    """Read bits from packed bytes using the same MSB-first convention.

    ``padding_bits`` is the number of unused least-significant bits in
    the final byte. Those bits are not readable.

    ``read_bit()`` / ``read_bits()`` raise ``IndexError`` when no valid
    bits remain (including an empty payload).
    """

    def __init__(self, payload: bytes, padding_bits: int = 0) -> None:
        if not 0 <= padding_bits <= 7:
            raise ValueError(f"padding_bits must be 0–7, got {padding_bits}")
        if not payload and padding_bits != 0:
            raise ValueError("empty payload cannot have padding bits")

        self._payload = payload
        self._valid_bits = len(payload) * 8 - padding_bits
        self._index = 0

    @property
    def remaining_bits(self) -> int:
        """Number of valid bits not yet consumed."""
        return self._valid_bits - self._index

    def read_bit(self) -> int:
        """Read the next valid bit as ``0`` or ``1``."""
        if self._index >= self._valid_bits:
            raise IndexError("read beyond available valid bits")

        byte_index = self._index // 8
        bit_offset = self._index % 8  # 0 = MSB
        self._index += 1
        return (self._payload[byte_index] >> (7 - bit_offset)) & 1

    def read_bits(self, count: int) -> str:
        """Read ``count`` valid bits and return them as a ``'0'``/``'1'`` string."""
        if count < 0:
            raise ValueError(f"count must be non-negative, got {count}")
        if count > self.remaining_bits:
            raise IndexError("read beyond available valid bits")
        return "".join("1" if self.read_bit() else "0" for _ in range(count))
