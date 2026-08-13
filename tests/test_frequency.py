"""Tests for frequency analysis."""

from __future__ import annotations

from src.frequency import count_frequencies, sorted_frequency_items


def test_count_simple_ascii() -> None:
    data = b"aab"
    freqs = count_frequencies(data)
    assert freqs == {ord("a"): 2, ord("b"): 1}


def test_count_empty() -> None:
    assert count_frequencies(b"") == {}


def test_count_single_byte_repeated() -> None:
    data = b"xxxx"
    assert count_frequencies(data) == {ord("x"): 4}


def test_count_all_unique() -> None:
    data = bytes(range(256))
    freqs = count_frequencies(data)
    assert len(freqs) == 256
    assert all(count == 1 for count in freqs.values())


def test_count_spaces_newlines_punctuation() -> None:
    data = b"Hi!\n\t "
    freqs = count_frequencies(data)
    assert freqs[ord("H")] == 1
    assert freqs[ord("i")] == 1
    assert freqs[ord("!")] == 1
    assert freqs[ord("\n")] == 1
    assert freqs[ord("\t")] == 1
    assert freqs[ord(" ")] == 1


def test_count_utf8_bytes() -> None:
    # "é" is UTF-8 C3 A9 — frequency is over bytes, not Unicode code points.
    data = "café".encode("utf-8")
    freqs = count_frequencies(data)
    assert freqs[ord("c")] == 1
    assert freqs[ord("a")] == 1
    assert freqs[ord("f")] == 1
    assert freqs[0xC3] == 1
    assert freqs[0xA9] == 1
    assert sum(freqs.values()) == len(data)


def test_sorted_frequency_items_by_symbol() -> None:
    freqs = {ord("z"): 9, ord("a"): 2, ord("m"): 1}
    items = sorted_frequency_items(freqs)
    assert items == [(ord("a"), 2), (ord("m"), 1), (ord("z"), 9)]


def test_sorted_frequency_items_empty() -> None:
    assert sorted_frequency_items({}) == []
