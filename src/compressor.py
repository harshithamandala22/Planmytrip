"""End-to-end Huffman compress / decompress pipeline.

This version reads entire files into memory. Encoding uses ``BitWriter``
incrementally so a giant ASCII bit-string is never materialised.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence, TextIO, Union

from src.decoder import DecodeError, decode_data
from src.encoder import EncodeError, encode_data
from src.file_format import (
    MAGIC,
    HuffFormatError,
    compute_crc32,
    read_huff_file,
    verify_crc32,
    write_huff_file,
)
from src.frequency import count_frequencies, sorted_frequency_items
from src.huffman_tree import build_tree, generate_codes

PathLike = Union[str, Path]


class CompressionError(ValueError):
    """Raised when compression fails."""


class DecompressionError(ValueError):
    """Raised when decompression fails."""


@dataclass(frozen=True)
class CompressionStats:
    """Statistics for a completed compression."""

    original_size: int
    compressed_size: int
    compression_ratio: float | None
    space_savings_percent: float | None
    unique_symbols: int


@dataclass(frozen=True)
class DecompressionStats:
    """Statistics for a completed decompression."""

    compressed_size: int
    decompressed_size: int
    unique_symbols: int
    verified_crc: bool
    compression_ratio: float | None


def _ratio_and_savings(
    original_size: int, compressed_size: int
) -> tuple[float | None, float | None]:
    if original_size == 0:
        return None, None
    ratio = compressed_size / original_size
    savings = (1.0 - ratio) * 100.0
    return ratio, savings


def compress(input_path: PathLike, output_path: PathLike) -> CompressionStats:
    """Compress a file into a ``.huff`` archive.

    Pipeline: read → frequencies → tree → codes → bit encode → CRC → write.

    Raises:
        CompressionError: If the input cannot be read or encoding fails.
    """
    in_path = Path(input_path)
    out_path = Path(output_path)

    try:
        data = in_path.read_bytes()
    except OSError as exc:
        raise CompressionError(f"cannot read input file: {in_path}") from exc

    frequencies = count_frequencies(data)
    root = build_tree(frequencies)
    codes = generate_codes(root)

    try:
        payload, padding_bits = encode_data(data, codes)
    except EncodeError as exc:
        raise CompressionError(str(exc)) from exc

    crc = compute_crc32(data)

    try:
        write_huff_file(
            out_path,
            frequencies=frequencies,
            original_size=len(data),
            padding_bits=padding_bits,
            payload=payload,
            crc32=crc,
        )
    except HuffFormatError as exc:
        raise CompressionError(f"failed to write .huff file: {exc}") from exc
    except OSError as exc:
        raise CompressionError(f"cannot write output file: {out_path}") from exc

    compressed_size = out_path.stat().st_size
    ratio, savings = _ratio_and_savings(len(data), compressed_size)

    return CompressionStats(
        original_size=len(data),
        compressed_size=compressed_size,
        compression_ratio=ratio,
        space_savings_percent=savings,
        unique_symbols=len(frequencies),
    )


def decompress(input_path: PathLike, output_path: PathLike) -> DecompressionStats:
    """Decompress a ``.huff`` archive to the original bytes.

    Reconstructs the Huffman tree solely from metadata in the archive.
    Writes the output only after size and CRC-32 checks succeed.

    Raises:
        DecompressionError: On format, decode, size, or CRC failure.
    """
    in_path = Path(input_path)
    out_path = Path(output_path)

    try:
        compressed_size = in_path.stat().st_size
        huff = read_huff_file(in_path)
    except HuffFormatError as exc:
        raise DecompressionError(f"invalid .huff file: {exc}") from exc
    except OSError as exc:
        raise DecompressionError(f"cannot read compressed file: {in_path}") from exc

    root = build_tree(huff.frequencies)

    try:
        decoded = decode_data(
            huff.payload,
            huff.padding_bits,
            root,
            huff.original_size,
        )
    except DecodeError as exc:
        raise DecompressionError(f"decode failed: {exc}") from exc

    if len(decoded) != huff.original_size:
        raise DecompressionError(
            f"decoded size mismatch: expected {huff.original_size}, "
            f"got {len(decoded)}"
        )

    try:
        verify_crc32(decoded, huff.crc32)
    except HuffFormatError as exc:
        raise DecompressionError(str(exc)) from exc

    try:
        out_path.write_bytes(decoded)
    except OSError as exc:
        raise DecompressionError(f"cannot write output file: {out_path}") from exc

    ratio, _ = _ratio_and_savings(len(decoded), compressed_size)

    return DecompressionStats(
        compressed_size=compressed_size,
        decompressed_size=len(decoded),
        unique_symbols=len(huff.frequencies),
        verified_crc=True,
        compression_ratio=ratio,
    )


def _format_bytes(n: int) -> str:
    return f"{n} byte" if n == 1 else f"{n} bytes"


def _format_ratio(ratio: float | None) -> str:
    if ratio is None:
        return "n/a (empty input)"
    return f"{ratio:.3f}"


def _format_savings(savings: float | None) -> str:
    if savings is None:
        return "n/a (empty input)"
    return f"{savings:.1f}%"


def format_symbol(symbol: int) -> str:
    """Return a safe display form for a byte value (never decoded as UTF-8)."""
    if 32 <= symbol <= 126:
        return repr(chr(symbol))
    return f"0x{symbol:02X}"


def _require_existing_file(path: Path, label: str) -> None:
    if not path.exists():
        raise CompressionError(f"{label} does not exist: {path}")
    if not path.is_file():
        raise CompressionError(f"{label} is not a file: {path}")


def _require_writable_output(path: Path) -> None:
    if path.exists():
        raise CompressionError(f"output already exists: {path}")
    parent = path.parent
    if parent.exists() and not parent.is_dir():
        raise CompressionError(f"invalid output path: {path}")
    if not parent.exists():
        raise CompressionError(f"output directory does not exist: {parent}")


def _print_compress_stats(stats: CompressionStats, out: TextIO) -> None:
    print(f"Original size:      {_format_bytes(stats.original_size)}", file=out)
    print(f"Compressed size:    {_format_bytes(stats.compressed_size)}", file=out)
    print(f"Compression ratio:  {_format_ratio(stats.compression_ratio)}", file=out)
    print(f"Space savings:      {_format_savings(stats.space_savings_percent)}", file=out)
    print(f"Unique symbols:     {stats.unique_symbols}", file=out)


def _print_decompress_stats(stats: DecompressionStats, out: TextIO) -> None:
    print(f"Compressed size:    {_format_bytes(stats.compressed_size)}", file=out)
    print(f"Decompressed size:  {_format_bytes(stats.decompressed_size)}", file=out)
    print(f"Unique symbols:     {stats.unique_symbols}", file=out)
    status = "passed" if stats.verified_crc else "failed"
    print(f"CRC verification:   {status}", file=out)


def inspect_huff(input_path: PathLike) -> None:
    """Print ``.huff`` metadata without decompressing the payload.

    Used by the CLI ``info`` command. Raises ``HuffFormatError`` /
    ``OSError`` for invalid or missing files.
    """
    path = Path(input_path)
    compressed_size = path.stat().st_size
    huff = read_huff_file(path)
    ratio, savings = _ratio_and_savings(huff.original_size, compressed_size)

    print(f"File:               {path}")
    print(f"Format:             {MAGIC.decode('ascii')}")
    print(f"Version:            {huff.version}")
    print(f"Original size:      {_format_bytes(huff.original_size)}")
    print(f"Compressed size:    {_format_bytes(compressed_size)}")
    print(f"Unique symbols:     {len(huff.frequencies)}")
    print(f"Payload size:       {_format_bytes(huff.payload_length)}")
    print(f"Padding bits:       {huff.padding_bits}")
    print(f"CRC-32:             0x{huff.crc32:08X}")
    print(f"Compression ratio:  {_format_ratio(ratio)}")
    print(f"Space savings:      {_format_savings(savings)}")
    print()
    print("Symbol   Byte   Frequency")
    print("--------------------------------")
    if not huff.frequencies:
        print("(empty frequency table)")
        return
    for symbol, freq in sorted_frequency_items(huff.frequencies):
        print(f"{format_symbol(symbol):<8} {symbol:<6} {freq}")


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="python -m src.compressor",
        description="Lossless Huffman-based file compressor and decompressor.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    compress_p = sub.add_parser(
        "compress",
        help="compress a file into a .huff archive",
        description="Compress INPUT into OUTPUT using Huffman coding.",
    )
    compress_p.add_argument("input", help="path to the original file")
    compress_p.add_argument("output", help="path for the .huff archive")

    decompress_p = sub.add_parser(
        "decompress",
        help="restore a file from a .huff archive",
        description="Decompress INPUT (.huff) to OUTPUT using stored metadata.",
    )
    decompress_p.add_argument("input", help="path to the .huff archive")
    decompress_p.add_argument("output", help="path for the restored file")

    info_p = sub.add_parser(
        "info",
        help="show .huff metadata without decompressing",
        description="Inspect a .huff file header, frequency table, and CRC.",
    )
    info_p.add_argument("input", help="path to the .huff archive")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point. Returns a process exit code (0 on success)."""
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code
        return 0 if code is None else int(code)

    try:
        if args.command == "compress":
            in_path = Path(args.input)
            out_path = Path(args.output)
            _require_existing_file(in_path, "input file")
            _require_writable_output(out_path)
            stats = compress(in_path, out_path)
            _print_compress_stats(stats, sys.stdout)
            return 0

        if args.command == "decompress":
            in_path = Path(args.input)
            out_path = Path(args.output)
            _require_existing_file(in_path, "input file")
            _require_writable_output(out_path)
            stats = decompress(in_path, out_path)
            _print_decompress_stats(stats, sys.stdout)
            return 0

        if args.command == "info":
            in_path = Path(args.input)
            _require_existing_file(in_path, "input file")
            inspect_huff(in_path)
            return 0

        print(f"error: unknown command {args.command!r}", file=sys.stderr)
        return 2
    except (CompressionError, DecompressionError, HuffFormatError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
