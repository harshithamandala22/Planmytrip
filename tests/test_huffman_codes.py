"""Tests for Huffman prefix-free code generation."""

from __future__ import annotations

from src.huffman_tree import build_tree, generate_codes
from src.node import HuffmanNode


def assert_prefix_free(codes: dict[int, str]) -> None:
    """Assert that no code is a prefix of another distinct code.

    A single-symbol mapping ``{s: "0"}`` is prefix-free because there is
    no second code to compare against.
    """
    bit_strings = list(codes.values())
    for i, code_a in enumerate(bit_strings):
        for j, code_b in enumerate(bit_strings):
            if i == j:
                continue
            assert not code_b.startswith(code_a), (
                f"code {code_a!r} is a prefix of {code_b!r}"
            )


def leaf_paths(root: HuffmanNode) -> dict[int, str]:
    """Return the root-to-leaf bit path for every symbol (left=0, right=1).

    A single-leaf tree has no edges, so the conventional code ``"0"`` is
    returned for that symbol.
    """
    if root.is_leaf:
        assert root.symbol is not None
        return {root.symbol: "0"}

    paths: dict[int, str] = {}

    def walk(node: HuffmanNode, prefix: str) -> None:
        if node.is_leaf:
            assert node.symbol is not None
            paths[node.symbol] = prefix
            return
        assert node.left is not None and node.right is not None
        walk(node.left, prefix + "0")
        walk(node.right, prefix + "1")

    walk(root, "")
    return paths


def test_empty_tree() -> None:
    assert generate_codes(None) == {}


def test_single_symbol_code_is_zero() -> None:
    root = build_tree({ord("a"): 10})
    codes = generate_codes(root)
    assert codes == {ord("a"): "0"}
    assert_prefix_free(codes)


def test_two_symbol_tree() -> None:
    freqs = {ord("a"): 2, ord("b"): 3}
    root = build_tree(freqs)
    codes = generate_codes(root)
    assert codes == {ord("a"): "0", ord("b"): "1"}
    assert_prefix_free(codes)


def test_multi_symbol_tree() -> None:
    freqs = {
        ord("a"): 5,
        ord("b"): 2,
        ord("c"): 1,
        ord("d"): 3,
        ord(" "): 8,
    }
    root = build_tree(freqs)
    codes = generate_codes(root)
    assert set(codes) == set(freqs)
    assert all(code and set(code) <= {"0", "1"} for code in codes.values())
    assert_prefix_free(codes)


def test_every_leaf_receives_exactly_one_code() -> None:
    freqs = {ord("a"): 5, ord("b"): 2, ord("r"): 2, ord("c"): 1, ord("d"): 1}
    root = build_tree(freqs)
    assert root is not None
    codes = generate_codes(root)
    assert len(codes) == len(freqs)
    assert set(codes) == set(freqs)


def test_every_input_symbol_has_a_code() -> None:
    freqs = {i: i + 1 for i in range(20)}
    codes = generate_codes(build_tree(freqs))
    for symbol in freqs:
        assert symbol in codes


def test_no_extra_symbols_appear() -> None:
    freqs = {ord("x"): 1, ord("y"): 2}
    codes = generate_codes(build_tree(freqs))
    assert set(codes.keys()) <= set(freqs.keys())
    assert set(codes.keys()) == set(freqs.keys())


def test_codes_contain_only_zero_and_one() -> None:
    freqs = {ord(c): n for n, c in enumerate("huffman", start=1)}
    codes = generate_codes(build_tree(freqs))
    for code in codes.values():
        assert code
        assert set(code) <= {"0", "1"}


def test_prefix_free_property() -> None:
    freqs = {ord("a"): 5, ord("b"): 9, ord("c"): 12, ord("d"): 13, ord("e"): 16}
    codes = generate_codes(build_tree(freqs))
    assert_prefix_free(codes)


def test_prefix_free_single_symbol() -> None:
    codes = generate_codes(build_tree({ord("z"): 1}))
    assert_prefix_free(codes)


def test_deterministic_code_generation() -> None:
    freqs = {ord("m"): 3, ord("a"): 3, ord("z"): 1, ord("b"): 2}
    first = generate_codes(build_tree(freqs))
    second = generate_codes(build_tree(freqs))
    assert first == second


def test_codes_match_root_to_leaf_paths() -> None:
    freqs = {
        ord("a"): 5,
        ord("b"): 2,
        ord("c"): 1,
        ord("d"): 3,
        ord(" "): 8,
    }
    root = build_tree(freqs)
    assert root is not None
    codes = generate_codes(root)
    assert codes == leaf_paths(root)


def test_code_lengths_match_tree_depth() -> None:
    freqs = {ord("a"): 1, ord("b"): 2, ord("c"): 4}
    root = build_tree(freqs)
    assert root is not None
    codes = generate_codes(root)
    paths = leaf_paths(root)
    for symbol, code in codes.items():
        assert len(code) == len(paths[symbol])
        assert code == paths[symbol]
