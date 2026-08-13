"""Tests for Huffman tree construction."""

from __future__ import annotations

import pytest

from src.huffman_tree import build_tree
from src.node import HuffmanNode


def collect_leaves(root: HuffmanNode | None) -> dict[int, int]:
    """Return ``{symbol: frequency}`` for every leaf under ``root``."""
    if root is None:
        return {}

    leaves: dict[int, int] = {}

    def walk(node: HuffmanNode) -> None:
        if node.is_leaf:
            assert node.symbol is not None
            leaves[node.symbol] = node.frequency
            return
        assert node.left is not None and node.right is not None
        walk(node.left)
        walk(node.right)

    walk(root)
    return leaves


def count_nodes(root: HuffmanNode | None) -> int:
    """Count all nodes (leaves + internal) in the tree."""
    if root is None:
        return 0
    if root.is_leaf:
        return 1
    assert root.left is not None and root.right is not None
    return 1 + count_nodes(root.left) + count_nodes(root.right)


def validate_tree(root: HuffmanNode, frequencies: dict[int, int]) -> None:
    """Assert Huffman tree invariants for a non-empty tree."""
    assert root is not None

    def walk(node: HuffmanNode) -> None:
        if node.is_leaf:
            assert node.symbol is not None
            assert node.left is None and node.right is None
            assert node.min_symbol_in_subtree == node.symbol
            return

        assert node.symbol is None
        assert node.left is not None and node.right is not None
        assert node.frequency == node.left.frequency + node.right.frequency
        assert node.min_symbol_in_subtree == min(
            node.left.min_symbol_in_subtree,
            node.right.min_symbol_in_subtree,
        )
        walk(node.left)
        walk(node.right)

    walk(root)

    leaves = collect_leaves(root)
    assert leaves == frequencies
    assert root.frequency == sum(frequencies.values())

    k = len(frequencies)
    assert count_nodes(root) == (1 if k == 1 else 2 * k - 1)


def tree_shape(root: HuffmanNode | None) -> object:
    """Structural fingerprint for deterministic-construction checks."""
    if root is None:
        return None
    if root.is_leaf:
        return ("leaf", root.symbol, root.frequency, root.creation_id)
    assert root.left is not None and root.right is not None
    return (
        "internal",
        root.frequency,
        root.min_symbol_in_subtree,
        root.creation_id,
        tree_shape(root.left),
        tree_shape(root.right),
    )


def test_empty_frequency_table() -> None:
    assert build_tree({}) is None


def test_single_symbol() -> None:
    freqs = {ord("a"): 10}
    root = build_tree(freqs)
    assert root is not None
    assert root.is_leaf
    assert root.symbol == ord("a")
    assert root.frequency == 10
    validate_tree(root, freqs)


def test_two_symbols() -> None:
    freqs = {ord("a"): 2, ord("b"): 3}
    root = build_tree(freqs)
    assert root is not None
    assert not root.is_leaf
    assert root.left is not None and root.right is not None
    assert root.left.is_leaf and root.right.is_leaf
    # First extract = lower heap_key: freq 2 'a' before freq 3 'b'
    assert root.left.symbol == ord("a")
    assert root.right.symbol == ord("b")
    assert root.frequency == 5
    validate_tree(root, freqs)


def test_multi_symbol_normal() -> None:
    freqs = {
        ord("a"): 5,
        ord("b"): 2,
        ord("c"): 1,
        ord("d"): 3,
        ord(" "): 8,
    }
    root = build_tree(freqs)
    assert root is not None
    validate_tree(root, freqs)


def test_equal_frequency_symbols() -> None:
    freqs = {ord("x"): 4, ord("y"): 4, ord("z"): 4}
    root = build_tree(freqs)
    assert root is not None
    validate_tree(root, freqs)
    # With equal freqs, min_symbol and creation_id decide extract order.
    # Leaves created in symbol order: x id=0, y id=1, z id=2.
    # First merge: x then y → parent min_sym=x.
    assert root.frequency == 12


def test_deterministic_tree_construction() -> None:
    freqs = {ord("m"): 3, ord("a"): 3, ord("z"): 1, ord("b"): 2}
    first = build_tree(freqs)
    second = build_tree(freqs)
    assert tree_shape(first) == tree_shape(second)


def test_root_frequency_equals_total() -> None:
    freqs = {1: 7, 2: 11, 3: 5}
    root = build_tree(freqs)
    assert root is not None
    assert root.frequency == 23


def test_internal_node_frequency_invariant() -> None:
    freqs = {10: 1, 20: 2, 30: 3, 40: 4}
    root = build_tree(freqs)
    assert root is not None
    validate_tree(root, freqs)


def test_correct_number_of_nodes() -> None:
    for k in range(1, 9):
        freqs = {i: i + 1 for i in range(k)}
        root = build_tree(freqs)
        assert root is not None
        expected = 1 if k == 1 else 2 * k - 1
        assert count_nodes(root) == expected


def test_every_symbol_appears_exactly_once() -> None:
    freqs = {ord("a"): 5, ord("b"): 2, ord("r"): 2, ord("c"): 1, ord("d"): 1}
    root = build_tree(freqs)
    leaves = collect_leaves(root)
    assert set(leaves) == set(freqs)
    assert len(leaves) == len(freqs)


def test_all_internal_nodes_have_two_children() -> None:
    freqs = {i: 1 for i in range(16)}
    root = build_tree(freqs)
    assert root is not None

    def check(node: HuffmanNode) -> None:
        if node.is_leaf:
            return
        assert node.left is not None
        assert node.right is not None
        check(node.left)
        check(node.right)

    check(root)
    validate_tree(root, freqs)


def test_child_order_is_extraction_order() -> None:
    """left = first extract_min, right = second — no reordering."""
    freqs = {ord("a"): 1, ord("b"): 2}
    root = build_tree(freqs)
    assert root is not None
    assert root.left is not None and root.right is not None
    assert root.left.heap_key() < root.right.heap_key()
    assert root.left.symbol == ord("a")
    assert root.right.symbol == ord("b")


def test_invalid_frequency_raises() -> None:
    with pytest.raises(ValueError):
        build_tree({ord("a"): 0})
    with pytest.raises(ValueError):
        build_tree({ord("a"): -1})


def test_invalid_symbol_raises() -> None:
    with pytest.raises(ValueError):
        build_tree({256: 1})
