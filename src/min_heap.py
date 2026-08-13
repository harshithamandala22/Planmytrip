"""Custom array-backed binary MinHeap for Huffman tree construction.

Ordering uses ``HuffmanNode.heap_key()`` —
``(frequency, minimum_symbol_in_subtree, creation_id)``.

This module does **not** use Python's ``heapq``.
"""

from __future__ import annotations

from src.node import HuffmanNode


class MinHeap:
    """Binary min-heap storing ``HuffmanNode`` instances.

    The heap invariant: for every index ``i``, the node at ``i`` is less than
    or equal to its children under ``heap_key()`` ordering.

    Empty-heap behavior:
        ``peek()`` and ``extract_min()`` raise ``IndexError``.
    """

    def __init__(self) -> None:
        self._data: list[HuffmanNode] = []

    def size(self) -> int:
        """Return the number of nodes currently in the heap."""
        return len(self._data)

    def is_empty(self) -> bool:
        """Return True if the heap contains no nodes."""
        return not self._data

    def peek(self) -> HuffmanNode:
        """Return the minimum node without removing it.

        Raises:
            IndexError: If the heap is empty.
        """
        if not self._data:
            raise IndexError("peek from empty MinHeap")
        return self._data[0]

    def insert(self, node: HuffmanNode) -> None:
        """Insert ``node`` and restore the heap invariant (sift up)."""
        self._data.append(node)
        self._sift_up(len(self._data) - 1)

    def extract_min(self) -> HuffmanNode:
        """Remove and return the minimum node.

        Raises:
            IndexError: If the heap is empty.
        """
        if not self._data:
            raise IndexError("extract_min from empty MinHeap")

        minimum = self._data[0]
        last = self._data.pop()
        if self._data:
            self._data[0] = last
            self._sift_down(0)
        return minimum

    @staticmethod
    def _precedes(a: HuffmanNode, b: HuffmanNode) -> bool:
        """Return True if ``a`` should come before ``b`` in min-heap order."""
        return a.heap_key() < b.heap_key()

    def _sift_up(self, index: int) -> None:
        data = self._data
        while index > 0:
            parent = (index - 1) // 2
            if not self._precedes(data[index], data[parent]):
                break
            data[index], data[parent] = data[parent], data[index]
            index = parent

    def _sift_down(self, index: int) -> None:
        data = self._data
        n = len(data)
        while True:
            left = 2 * index + 1
            right = left + 1
            smallest = index

            if left < n and self._precedes(data[left], data[smallest]):
                smallest = left
            if right < n and self._precedes(data[right], data[smallest]):
                smallest = right
            if smallest == index:
                break
            data[index], data[smallest] = data[smallest], data[index]
            index = smallest

    def __len__(self) -> int:
        return self.size()

    def __repr__(self) -> str:
        return f"MinHeap(size={self.size()})"
