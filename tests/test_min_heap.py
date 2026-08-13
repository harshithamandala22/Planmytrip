"""Tests for the custom MinHeap."""

from __future__ import annotations

import pytest

from src.min_heap import MinHeap
from src.node import HuffmanNode


def _leaf(freq: int, symbol: int, creation_id: int = 0) -> HuffmanNode:
    return HuffmanNode(frequency=freq, symbol=symbol, creation_id=creation_id)


def test_new_heap_is_empty() -> None:
    heap = MinHeap()
    assert heap.is_empty()
    assert heap.size() == 0
    assert len(heap) == 0


def test_insert_and_size() -> None:
    heap = MinHeap()
    heap.insert(_leaf(3, ord("a")))
    heap.insert(_leaf(1, ord("b")))
    assert heap.size() == 2
    assert not heap.is_empty()


def test_peek_returns_minimum_without_removing() -> None:
    heap = MinHeap()
    heap.insert(_leaf(5, ord("x")))
    heap.insert(_leaf(2, ord("y")))
    heap.insert(_leaf(9, ord("z")))
    peeked = heap.peek()
    assert peeked.frequency == 2
    assert peeked.symbol == ord("y")
    assert heap.size() == 3


def test_extract_min_ordering_by_frequency() -> None:
    heap = MinHeap()
    nodes = [
        _leaf(5, ord("c")),
        _leaf(1, ord("a")),
        _leaf(3, ord("b")),
        _leaf(2, ord("d")),
    ]
    for node in nodes:
        heap.insert(node)

    extracted = [heap.extract_min().frequency for _ in range(4)]
    assert extracted == [1, 2, 3, 5]
    assert heap.is_empty()


def test_equal_frequencies_ordered_by_min_symbol() -> None:
    heap = MinHeap()
    heap.insert(_leaf(4, ord("z"), creation_id=0))
    heap.insert(_leaf(4, ord("a"), creation_id=1))
    heap.insert(_leaf(4, ord("m"), creation_id=2))

    symbols = [heap.extract_min().symbol for _ in range(3)]
    assert symbols == [ord("a"), ord("m"), ord("z")]


def test_equal_freq_and_symbol_ordered_by_creation_id() -> None:
    # Same frequency and same min_symbol (both leaves with symbol 65).
    # creation_id must decide the order.
    heap = MinHeap()
    later = HuffmanNode(
        frequency=7,
        symbol=None,
        creation_id=5,
        min_symbol_in_subtree=65,
    )
    earlier = HuffmanNode(
        frequency=7,
        symbol=None,
        creation_id=2,
        min_symbol_in_subtree=65,
    )
    heap.insert(later)
    heap.insert(earlier)

    first = heap.extract_min()
    second = heap.extract_min()
    assert first.creation_id == 2
    assert second.creation_id == 5


def test_heap_key_deterministic_tie_break_rule() -> None:
    """Verify extract order matches sorted heap_key() tuples exactly."""
    nodes = [
        HuffmanNode(frequency=3, symbol=ord("c"), creation_id=9),
        HuffmanNode(frequency=1, symbol=ord("z"), creation_id=1),
        HuffmanNode(frequency=3, symbol=ord("a"), creation_id=4),
        HuffmanNode(frequency=1, symbol=ord("a"), creation_id=8),
        HuffmanNode(
            frequency=3,
            symbol=None,
            creation_id=2,
            min_symbol_in_subtree=ord("a"),
        ),
        HuffmanNode(frequency=2, symbol=ord("b"), creation_id=0),
    ]

    expected_order = sorted(nodes, key=lambda n: n.heap_key())

    heap = MinHeap()
    # Insert in a scrambled order to ensure the heap, not insert order, decides.
    for node in reversed(nodes):
        heap.insert(node)

    extracted = [heap.extract_min() for _ in range(len(nodes))]
    assert [n.heap_key() for n in extracted] == [n.heap_key() for n in expected_order]


def test_repeated_insert_extract() -> None:
    heap = MinHeap()
    for i in range(20):
        heap.insert(_leaf(20 - i, i % 256, creation_id=i))

    previous_key = (-1, -1, -1)
    while not heap.is_empty():
        node = heap.extract_min()
        assert node.heap_key() >= previous_key
        previous_key = node.heap_key()

    # Refill and drain again
    for freq in (5, 1, 4, 2, 3):
        heap.insert(_leaf(freq, freq, creation_id=freq))
    freqs = [heap.extract_min().frequency for _ in range(5)]
    assert freqs == [1, 2, 3, 4, 5]


def test_peek_empty_raises() -> None:
    heap = MinHeap()
    with pytest.raises(IndexError, match="peek"):
        heap.peek()


def test_extract_min_empty_raises() -> None:
    heap = MinHeap()
    with pytest.raises(IndexError, match="extract_min"):
        heap.extract_min()


def test_single_element_heap() -> None:
    heap = MinHeap()
    node = _leaf(10, ord("q"))
    heap.insert(node)
    assert heap.peek() is node
    assert heap.extract_min() is node
    assert heap.is_empty()
