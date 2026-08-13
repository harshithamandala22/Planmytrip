"""CLI tests for python -m src.compressor."""

from __future__ import annotations

import struct
import subprocess
import sys
from pathlib import Path

from src.file_format import read_huff_file

ROOT = Path(__file__).resolve().parents[1]


def run_cli(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "src.compressor", *args],
        cwd=str(cwd or ROOT),
        capture_output=True,
        text=True,
    )


def test_help_top_level() -> None:
    result = run_cli("--help")
    assert result.returncode == 0
    assert "Huffman" in result.stdout
    assert "compress" in result.stdout
    assert "decompress" in result.stdout
    assert "info" in result.stdout


def test_help_subcommands() -> None:
    for command in ("compress", "decompress", "info"):
        result = run_cli(command, "--help")
        assert result.returncode == 0
        assert command in result.stdout


def test_compress_command(tmp_path: Path) -> None:
    src = tmp_path / "sample.txt"
    huff = tmp_path / "sample.huff"
    src.write_bytes(b"aaaabbc")
    result = run_cli("compress", str(src), str(huff))
    assert result.returncode == 0
    assert huff.is_file()
    assert "Original size:" in result.stdout
    assert "Compressed size:" in result.stdout
    assert "Compression ratio:" in result.stdout
    assert "Space savings:" in result.stdout
    assert "Unique symbols:" in result.stdout


def test_decompress_command(tmp_path: Path) -> None:
    src = tmp_path / "sample.txt"
    huff = tmp_path / "sample.huff"
    out = tmp_path / "restored.txt"
    src.write_bytes(b"hello CLI")
    assert run_cli("compress", str(src), str(huff)).returncode == 0
    result = run_cli("decompress", str(huff), str(out))
    assert result.returncode == 0
    assert out.read_bytes() == b"hello CLI"
    assert "CRC verification:   passed" in result.stdout
    assert "Decompressed size:" in result.stdout


def test_info_command(tmp_path: Path) -> None:
    src = tmp_path / "sample.txt"
    huff = tmp_path / "sample.huff"
    src.write_bytes(b"aa\n")
    assert run_cli("compress", str(src), str(huff)).returncode == 0
    result = run_cli("info", str(huff))
    assert result.returncode == 0
    assert "Format:             HUFF" in result.stdout
    assert "Version:" in result.stdout
    assert "Original size:" in result.stdout
    assert "Compressed size:" in result.stdout
    assert "Unique symbols:" in result.stdout
    assert "Payload size:" in result.stdout
    assert "Padding bits:" in result.stdout
    assert "CRC-32:" in result.stdout
    assert "Compression ratio:" in result.stdout
    assert "Space savings:" in result.stdout
    assert "Symbol" in result.stdout
    assert "Frequency" in result.stdout
    assert "0x0A" in result.stdout


def test_cli_round_trip(tmp_path: Path) -> None:
    original = "café\nline two".encode("utf-8")
    src = tmp_path / "input.txt"
    huff = tmp_path / "output.huff"
    restored = tmp_path / "restored.txt"
    src.write_bytes(original)
    assert run_cli("compress", str(src), str(huff)).returncode == 0
    assert run_cli("decompress", str(huff), str(restored)).returncode == 0
    assert restored.read_bytes() == original


def test_invalid_command() -> None:
    result = run_cli("explode")
    assert result.returncode != 0
    assert "traceback" not in result.stderr.lower()


def test_missing_input_file(tmp_path: Path) -> None:
    result = run_cli("compress", str(tmp_path / "missing.txt"), str(tmp_path / "out.huff"))
    assert result.returncode != 0
    assert "does not exist" in result.stderr
    assert "Traceback" not in result.stderr


def test_malformed_huff_file(tmp_path: Path) -> None:
    bad = tmp_path / "bad.huff"
    bad.write_bytes(b"NOTHUFF")
    result = run_cli("decompress", str(bad), str(tmp_path / "out.txt"))
    assert result.returncode != 0
    assert "error:" in result.stderr
    assert "Traceback" not in result.stderr
    assert not (tmp_path / "out.txt").exists()


def test_corrupted_huff_file(tmp_path: Path) -> None:
    src = tmp_path / "in.bin"
    huff = tmp_path / "x.huff"
    src.write_bytes(b"hello world hello")
    assert run_cli("compress", str(src), str(huff)).returncode == 0
    raw = bytearray(huff.read_bytes())
    raw[-1] ^= 0xFF
    huff.write_bytes(bytes(raw))
    result = run_cli("decompress", str(huff), str(tmp_path / "out.bin"))
    assert result.returncode != 0
    assert "error:" in result.stderr
    assert not (tmp_path / "out.bin").exists()


def test_crc_failure(tmp_path: Path) -> None:
    src = tmp_path / "in.bin"
    huff = tmp_path / "x.huff"
    src.write_bytes(b"crc test payload")
    assert run_cli("compress", str(src), str(huff)).returncode == 0
    meta = read_huff_file(huff)
    raw = bytearray(huff.read_bytes())
    crc_start = len(raw) - meta.payload_length - 4
    raw[crc_start : crc_start + 4] = struct.pack(">I", meta.crc32 ^ 0xFFFFFFFF)
    huff.write_bytes(bytes(raw))
    result = run_cli("decompress", str(huff), str(tmp_path / "out.bin"))
    assert result.returncode != 0
    assert "CRC-32" in result.stderr
    assert not (tmp_path / "out.bin").exists()


def test_success_exit_code_zero(tmp_path: Path) -> None:
    src = tmp_path / "a.txt"
    huff = tmp_path / "a.huff"
    src.write_bytes(b"ok")
    assert run_cli("compress", str(src), str(huff)).returncode == 0
    assert run_cli("info", str(huff)).returncode == 0


def test_output_already_exists(tmp_path: Path) -> None:
    src = tmp_path / "a.txt"
    huff = tmp_path / "a.huff"
    src.write_bytes(b"data")
    huff.write_bytes(b"existing")
    result = run_cli("compress", str(src), str(huff))
    assert result.returncode != 0
    assert "already exists" in result.stderr
    assert huff.read_bytes() == b"existing"
