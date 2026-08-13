"""Huffman tree node used for tree construction and decoding."""

from __future__ import annotations

from typing import Optional


class HuffmanNode:
    """A node in a Huffman binary tree.

    Leaf nodes carry a byte ``symbol``. Internal nodes have ``symbol is None``
    and combine two children. Ordering for the MinHeap uses the deterministic
    key ``(frequency, min_symbol_in_subtree, creation_id)``.

    Attributes:
        symbol: Byte value ``0–255`` for leaves; ``None`` for internal nodes.
        frequency: Total frequency of all symbols in this subtree.
        left: Left child (bit ``0``), or ``None``.
        right: Right child (bit ``1``), or ``None``.
        min_symbol_in_subtree: Smallest symbol in this subtree (tie-break).
        creation_id: Monotonic id assigned at construction (final tie-break).
    """

    __slots__ = (
        "symbol",
        "frequency",
        "left",
        "right",
        "min_symbol_in_subtree",
        "creation_id",
    )

    def __init__(
        self,
        frequency: int,
        *,
        symbol: Optional[int] = None,
        left: Optional[HuffmanNode] = None,
        right: Optional[HuffmanNode] = None,
        creation_id: int = 0,
        min_symbol_in_subtree: Optional[int] = None,
    ) -> None:
        if symbol is not None and not (0 <= symbol <= 255):
            raise ValueError(f"symbol must be a byte 0–255, got {symbol}")
        if frequency < 0:
            raise ValueError(f"frequency must be non-negative, got {frequency}")

        self.symbol = symbol
        self.frequency = frequency
        self.left = left
        self.right = right
        self.creation_id = creation_id

        if min_symbol_in_subtree is not None:
            self.min_symbol_in_subtree = min_symbol_in_subtree
        elif symbol is not None:
            self.min_symbol_in_subtree = symbol
        elif left is not None or right is not None:
            candidates: list[int] = []
            if left is not None:
                candidates.append(left.min_symbol_in_subtree)
            if right is not None:
                candidates.append(right.min_symbol_in_subtree)
            if not candidates:
                raise ValueError(
                    "internal node requires children or min_symbol_in_subtree"
                )
            self.min_symbol_in_subtree = min(candidates)
        else:
            # Empty / sentinel internal node — use a high sentinel for ordering.
            self.min_symbol_in_subtree = 256

    @property
    def is_leaf(self) -> bool:
        """Return True if this node represents a single symbol."""
        return self.left is None and self.right is None

    def heap_key(self) -> tuple[int, int, int]:
        """Return the deterministic MinHeap comparison key."""
        return (self.frequency, self.min_symbol_in_subtree, self.creation_id)

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, HuffmanNode):
            return NotImplemented
        return self.heap_key() < other.heap_key()

    def __repr__(self) -> str:
        if self.is_leaf:
            return (
                f"HuffmanNode(leaf symbol={self.symbol!r}, "
                f"freq={self.frequency}, id={self.creation_id})"
            )
        return (
            f"HuffmanNode(internal freq={self.frequency}, "
            f"min_sym={self.min_symbol_in_subtree}, id={self.creation_id})"
        )
