"""Local performance benchmark for the Huffman file compressor.

Measures end-to-end compression and decompression with ``time.perf_counter``.
Results are environment-dependent and are not a scientific claim of absolute
performance — they are a reproducible local check of relative behaviour.

Usage (from the project root):

    python benchmarks/run_benchmarks.py
"""

from __future__ import annotations

import json
import platform
import statistics
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

# Ensure project root is on sys.path when run as a script.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.compressor import compress, decompress  # noqa: E402
from src.encoder import encode_data  # noqa: E402
from src.file_format import compute_crc32  # noqa: E402
from src.frequency import count_frequencies  # noqa: E402
from src.huffman_tree import build_tree, generate_codes  # noqa: E402

RUNS = 5
RESULTS_PATH = Path(__file__).resolve().parent / "results.json"


@dataclass
class BenchmarkResult:
    dataset: str
    input_size: int
    compressed_size: int
    compression_ratio: float | None
    space_savings_percent: float | None
    compression_time_ms: float
    decompression_time_ms: float
    compression_time_min_ms: float
    compression_time_max_ms: float
    decompression_time_min_ms: float
    decompression_time_max_ms: float
    verified: bool
    stage_frequency_ms: float | None = None
    stage_tree_ms: float | None = None
    stage_codes_ms: float | None = None
    stage_encode_ms: float | None = None
    stage_decode_ms: float | None = None


def _english_sentence() -> bytes:
    return (
        b"The quick brown fox jumps over the lazy dog. "
        b"Pack my box with five dozen liquor jugs. "
    )


def _mixed_block() -> bytes:
    return (
        b"Hello, world! #42 @user...\n"
        b"Tabs\tand spaces  mixed.\r\n"
        b"digits 0123456789; punctuation: []{}()\n"
    )


def make_datasets() -> list[tuple[str, bytes]]:
    """Return deterministic (name, payload) pairs covering varied entropy."""
    import random

    datasets: list[tuple[str, bytes]] = []

    # Highly repetitive
    for size, label in ((1024, "1KB"), (10_240, "10KB"), (102_400, "100KB"), (1_048_576, "1MB")):
        pattern = b"AB"
        data = (pattern * ((size // len(pattern)) + 1))[:size]
        datasets.append((f"repetitive_{label}", data))

    # English-like text
    sentence = _english_sentence()
    for size, label in ((1024, "1KB"), (10_240, "10KB"), (102_400, "100KB"), (1_048_576, "1MB")):
        data = (sentence * ((size // len(sentence)) + 1))[:size]
        datasets.append((f"english_{label}", data))

    # Mixed text
    block = _mixed_block()
    for size, label in ((1024, "1KB"), (10_240, "10KB"), (102_400, "100KB"), (1_048_576, "1MB")):
        data = (block * ((size // len(block)) + 1))[:size]
        datasets.append((f"mixed_{label}", data))

    # Random bytes (fixed seed)
    for size, label in ((1024, "1KB"), (10_240, "10KB"), (102_400, "100KB"), (1_048_576, "1MB")):
        rng = random.Random(42)
        data = bytes(rng.getrandbits(8) for _ in range(size))
        datasets.append((f"random_{label}", data))

    # All 256 byte values repeated
    full = bytes(range(256))
    for size, label in ((1024, "1KB"), (10_240, "10KB"), (102_400, "100KB"), (1_048_576, "1MB")):
        data = (full * ((size // 256) + 1))[:size]
        datasets.append((f"all256_{label}", data))

    return datasets


def _time_stages(data: bytes) -> dict[str, float]:
    """Optional stage timings via public APIs (no production changes)."""
    t0 = time.perf_counter()
    freqs = count_frequencies(data)
    t1 = time.perf_counter()
    root = build_tree(freqs)
    t2 = time.perf_counter()
    codes = generate_codes(root)
    t3 = time.perf_counter()
    payload, padding = encode_data(data, codes)
    t4 = time.perf_counter()

    # Decode stage only (tree already built)
    from src.decoder import decode_data

    t5 = time.perf_counter()
    decoded = decode_data(payload, padding, root, len(data))
    t6 = time.perf_counter()
    if decoded != data:
        raise RuntimeError("stage timing decode mismatch")

    return {
        "frequency_ms": (t1 - t0) * 1000.0,
        "tree_ms": (t2 - t1) * 1000.0,
        "codes_ms": (t3 - t2) * 1000.0,
        "encode_ms": (t4 - t3) * 1000.0,
        "decode_ms": (t6 - t5) * 1000.0,
    }


def benchmark_one(name: str, data: bytes, runs: int = RUNS) -> BenchmarkResult:
    compress_ms: list[float] = []
    decompress_ms: list[float] = []
    compressed_size = 0

    with tempfile.TemporaryDirectory(prefix="huff_bench_") as tmp:
        tmp_path = Path(tmp)
        src = tmp_path / "input.bin"
        huff = tmp_path / "output.huff"
        restored = tmp_path / "restored.bin"
        src.write_bytes(data)

        for _ in range(runs):
            if huff.exists():
                huff.unlink()
            if restored.exists():
                restored.unlink()

            t0 = time.perf_counter()
            stats = compress(src, huff)
            t1 = time.perf_counter()
            dstats = decompress(huff, restored)
            t2 = time.perf_counter()

            recovered = restored.read_bytes()
            if recovered != data:
                raise RuntimeError(f"round-trip failed for {name}")
            if not dstats.verified_crc:
                raise RuntimeError(f"CRC verification failed for {name}")
            if compute_crc32(recovered) != compute_crc32(data):
                raise RuntimeError(f"CRC mismatch for {name}")

            compress_ms.append((t1 - t0) * 1000.0)
            decompress_ms.append((t2 - t1) * 1000.0)
            compressed_size = stats.compressed_size

        stages = _time_stages(data)

    ratio = None if not data else compressed_size / len(data)
    savings = None if ratio is None else (1.0 - ratio) * 100.0

    return BenchmarkResult(
        dataset=name,
        input_size=len(data),
        compressed_size=compressed_size,
        compression_ratio=ratio,
        space_savings_percent=savings,
        compression_time_ms=statistics.median(compress_ms),
        decompression_time_ms=statistics.median(decompress_ms),
        compression_time_min_ms=min(compress_ms),
        compression_time_max_ms=max(compress_ms),
        decompression_time_min_ms=min(decompress_ms),
        decompression_time_max_ms=max(decompress_ms),
        verified=True,
        stage_frequency_ms=stages["frequency_ms"],
        stage_tree_ms=stages["tree_ms"],
        stage_codes_ms=stages["codes_ms"],
        stage_encode_ms=stages["encode_ms"],
        stage_decode_ms=stages["decode_ms"],
    )


def _fmt_size(n: int) -> str:
    if n >= 1_048_576:
        return f"{n / 1_048_576:.2f} MB"
    if n >= 1024:
        return f"{n / 1024:.1f} KB"
    return f"{n} B"


def _fmt_ratio(r: float | None) -> str:
    return "n/a" if r is None else f"{r:.3f}"


def _fmt_savings(s: float | None) -> str:
    return "n/a" if s is None else f"{s:.1f}%"


def print_table(results: list[BenchmarkResult]) -> None:
    headers = (
        "Dataset",
        "Size",
        ".huff Size",
        "Ratio",
        "Savings",
        "Compress ms",
        "Decompress ms",
    )
    rows: list[tuple[str, ...]] = []
    for r in results:
        rows.append(
            (
                r.dataset,
                _fmt_size(r.input_size),
                _fmt_size(r.compressed_size),
                _fmt_ratio(r.compression_ratio),
                _fmt_savings(r.space_savings_percent),
                f"{r.compression_time_ms:.2f}",
                f"{r.decompression_time_ms:.2f}",
            )
        )

    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def fmt_row(cells: tuple[str, ...]) -> str:
        return " | ".join(cell.ljust(widths[i]) for i, cell in enumerate(cells))

    print(fmt_row(headers))
    print("-+-".join("-" * w for w in widths))
    for row in rows:
        print(fmt_row(row))


def main() -> int:
    print("Algorithmic File Compressor - local benchmark")
    print(f"Python:   {sys.version.split()[0]}")
    print(f"Platform: {platform.platform()}")
    print(f"Machine:  {platform.machine()}")
    print(f"Runs/dataset (median reported): {RUNS}")
    print()

    datasets = make_datasets()
    results: list[BenchmarkResult] = []

    for name, data in datasets:
        print(f"Benchmarking {name} ({_fmt_size(len(data))})...", flush=True)
        result = benchmark_one(name, data)
        results.append(result)

    print()
    print_table(results)
    print()

    # Brief stage timing sample on one mid-size english dataset
    sample = next(r for r in results if r.dataset == "english_100KB")
    print("Optional stage timing sample (english_100KB, single timed pass):")
    print(f"  frequency analysis: {sample.stage_frequency_ms:.2f} ms")
    print(f"  tree construction:  {sample.stage_tree_ms:.2f} ms")
    print(f"  code generation:    {sample.stage_codes_ms:.2f} ms")
    print(f"  encoding:           {sample.stage_encode_ms:.2f} ms")
    print(f"  decoding:           {sample.stage_decode_ms:.2f} ms")
    print()

    payload = {
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "machine": platform.machine(),
            "runs_per_dataset": RUNS,
            "note": (
                "Local performance benchmark; results are environment-dependent "
                "and not a scientific claim of absolute performance."
            ),
        },
        "results": [asdict(r) for r in results],
    }
    RESULTS_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {RESULTS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
