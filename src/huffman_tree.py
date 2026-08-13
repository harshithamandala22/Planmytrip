"""Huffman binary tree construction and prefix-free code generation."""

from __future__ import annotations

from src.min_heap import MinHeap
from src.node import HuffmanNode


def build_tree(frequencies: dict[int, int]) -> HuffmanNode | None:
    """Build a Huffman tree from a byte-frequency mapping.

    Leaf nodes are created in ascending symbol order so ``creation_id``
    assignment (and therefore the final tree shape) is deterministic for a
    given frequency table. Child placement follows heap extraction order:
    ``left`` is the first ``extract_min()``, ``right`` is the second.

    Args:
        frequencies: Mapping of byte value ``0–255`` to a positive count.

    Returns:
        The root ``HuffmanNode``, or ``None`` if ``frequencies`` is empty.

    Raises:
        ValueError: If any frequency is not a positive integer.
    """
    if not frequencies:
        return None

    for symbol, freq in frequencies.items():
        if not isinstance(freq, int) or freq <= 0:
            raise ValueError(
                f"frequency for symbol {symbol} must be a positive int, got {freq!r}"
            )
        if not (0 <= symbol <= 255):
            raise ValueError(f"symbol must be a byte 0–255, got {symbol}")

    next_id = 0
    heap = MinHeap()

    # Deterministic leaf creation order: sorted by symbol.
    for symbol, freq in sorted(frequencies.items(), key=lambda item: item[0]):
        leaf = HuffmanNode(frequency=freq, symbol=symbol, creation_id=next_id)
        next_id += 1
        heap.insert(leaf)

    # Single unique symbol → one leaf root (no internal nodes).
    if heap.size() == 1:
        return heap.extract_min()

    while heap.size() > 1:
        left = heap.extract_min()
        right = heap.extract_min()
        parent = HuffmanNode(
            frequency=left.frequency + right.frequency,
            left=left,
            right=right,
            creation_id=next_id,
        )
        next_id += 1
        heap.insert(parent)

    return heap.extract_min()


def generate_codes(root: HuffmanNode | None) -> dict[int, str]:
    """Generate prefix-free Huffman codes by walking the tree.

    Left edges contribute ``"0"`` and right edges contribute ``"1"``.
    Codes are derived only from the tree shape; nothing is hardcoded.

    Args:
        root: Huffman tree root, or ``None`` for an empty input.

    Returns:
        Mapping of byte symbol ``0–255`` to a bit-string code. Empty tree
        yields ``{}``. A single-leaf tree is assigned the code ``"0"``.
    """
    if root is None:
        return {}

    if root.is_leaf:
        if root.symbol is None:
            raise ValueError("leaf node is missing a symbol")
        return {root.symbol: "0"}

    codes: dict[int, str] = {}

    def walk(node: HuffmanNode, prefix: str) -> None:
        if node.is_leaf:
            if node.symbol is None:
                raise ValueError("leaf node is missing a symbol")
            codes[node.symbol] = prefix
            return
        if node.left is not None:
            walk(node.left, prefix + "0")
        if node.right is not None:
            walk(node.right, prefix + "1")

    walk(root, "")
    return codes
