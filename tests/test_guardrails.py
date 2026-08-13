"""Guardrails: no forbidden compression/heap libraries in the core path."""

from __future__ import annotations

from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"


def _read(name: str) -> str:
    return (SRC / name).read_text(encoding="utf-8")


def test_min_heap_does_not_import_heapq() -> None:
    text = _read("min_heap.py")
    assert "import heapq" not in text
    assert "from heapq" not in text


def test_huffman_tree_does_not_import_heapq() -> None:
    text = _read("huffman_tree.py")
    assert "import heapq" not in text
    assert "from heapq" not in text


def test_no_compression_libraries_used_for_encoding() -> None:
    forbidden = ("gzip", "bz2", "lzma", "zipfile")
    for path in SRC.glob("*.py"):
        text = path.read_text(encoding="utf-8")
        for name in forbidden:
            assert f"import {name}" not in text, path.name
            assert f"from {name}" not in text, path.name
    # zlib may appear only for crc32 in file_format.py
    for path in SRC.glob("*.py"):
        text = path.read_text(encoding="utf-8")
        if path.name == "file_format.py":
            assert "zlib.crc32" in text
            assert "zlib.compress" not in text
            continue
        assert "import zlib" not in text
        assert "from zlib" not in text
