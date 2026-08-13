"""Tests for HuffmanNode."""

from __future__ import annotations

import pytest

from src.node import HuffmanNode


def test_leaf_node_basics() -> None:
    node = HuffmanNode(frequency=5, symbol=ord("a"), creation_id=0)
    assert node.is_leaf
    assert node.symbol == ord("a")
    assert node.frequency == 5
    assert node.min_symbol_in_subtree == ord("a")
    assert node.left is None
    assert node.right is None


def test_internal_node_min_symbol_from_children() -> None:
    left = HuffmanNode(frequency=2, symbol=ord("z"), creation_id=0)
    right = HuffmanNode(frequency=3, symbol=ord("a"), creation_id=1)
    parent = HuffmanNode(
        frequency=5,
        left=left,
        right=right,
        creation_id=2,
    )
    assert not parent.is_leaf
    assert parent.symbol is None
    assert parent.min_symbol_in_subtree == ord("a")
    assert parent.frequency == 5


def test_heap_key_ordering() -> None:
    low_freq = HuffmanNode(frequency=1, symbol=ord("z"), creation_id=10)
    high_freq = HuffmanNode(frequency=2, symbol=ord("a"), creation_id=0)
    assert low_freq < high_freq

    # Same frequency → smaller min_symbol wins.
    a = HuffmanNode(frequency=3, symbol=ord("a"), creation_id=5)
    b = HuffmanNode(frequency=3, symbol=ord("b"), creation_id=1)
    assert a < b

    # Same frequency and min_symbol → smaller creation_id wins.
    first = HuffmanNode(
        frequency=4,
        symbol=None,
        creation_id=1,
        min_symbol_in_subtree=10,
    )
    second = HuffmanNode(
        frequency=4,
        symbol=None,
        creation_id=2,
        min_symbol_in_subtree=10,
    )
    assert first < second


def test_invalid_symbol_raises() -> None:
    with pytest.raises(ValueError):
        HuffmanNode(frequency=1, symbol=256)


def test_negative_frequency_raises() -> None:
    with pytest.raises(ValueError):
        HuffmanNode(frequency=-1, symbol=0)
