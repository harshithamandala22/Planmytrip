# Algorithmic File Compressor

From-scratch **lossless** file compression and decompression in Python 3 using **Huffman coding**. The project implements the core algorithms explicitly — custom MinHeap, binary tree construction, prefix-free code generation, and real bit-level packing — rather than wrapping gzip, zlib, bz2, lzma, or zipfile.

## Overview

Given an arbitrary byte file, the compressor:

1. Counts byte frequencies
2. Builds a Huffman tree with a custom binary MinHeap
3. Generates prefix-free variable-length codes
4. Packs those bits into a binary payload
5. Writes a self-contained `.huff` file with frequency metadata and a CRC-32 checksum

Decompression rebuilds the **same** tree from the stored frequency table alone, walks the bitstream, verifies CRC-32, and restores the original bytes exactly.

## Key Features

- Huffman coding with frequency analysis
- Custom array-backed MinHeap (no `heapq` for tree construction)
- Deterministic binary tree construction and code generation
- Prefix-free variable-length codes
- MSB-first bit packing (`BitWriter` / `BitReader`)
- Custom `.huff` binary format with sorted frequency metadata
- Metadata-based Huffman tree reconstruction (no original file required)
- CRC-32 integrity verification (`zlib.crc32` used **only** as a checksum)
- CLI: `compress`, `decompress`, `info`
- Byte-exact round-trip verification in tests and benchmarks

## Architecture

```mermaid
flowchart TD
    A[Input bytes] --> B[Frequency analysis]
    B --> C[Custom MinHeap]
    C --> D[Huffman tree]
    D --> E[Code generation]
    E --> F[Bit packing]
    B --> G[Metadata]
    F --> H[.huff file]
    G --> H
```

```mermaid
flowchart TD
    A[.huff file] --> B[Read metadata]
    B --> C[Rebuild Huffman tree]
    B --> D[BitReader on payload]
    C --> E[Tree traversal decode]
    D --> E
    E --> F[CRC-32 verify]
    F --> G[Original bytes]
```

| Module | Responsibility |
|--------|----------------|
| `src/frequency.py` | Byte frequency counting |
| `src/node.py` | Huffman node + heap key |
| `src/min_heap.py` | Custom binary MinHeap |
| `src/huffman_tree.py` | Tree build + prefix-free codes |
| `src/bit_io.py` | Bit packing / unpacking |
| `src/encoder.py` | Incremental encode via `BitWriter` |
| `src/decoder.py` | Tree-walk decode via `BitReader` |
| `src/file_format.py` | `.huff` serialize / deserialize + CRC |
| `src/compressor.py` | Pipeline APIs + CLI |

## Algorithm

Huffman coding assigns **shorter bit strings to more frequent symbols** and longer strings to rarer ones. Because codes are **prefix-free** (no code is a prefix of another), a bitstream can be decoded unambiguously by walking the tree: `0` → left, `1` → right, emit a symbol at each leaf, then return to the root.

Tree construction:

1. Create one leaf per unique byte
2. Insert leaves into a MinHeap ordered by `(frequency, min_symbol_in_subtree, creation_id)`
3. Repeatedly extract two minima, merge into an internal node, reinsert
4. Stop when one root remains

Leaves are created in ascending symbol order so the shape is deterministic for a given frequency table.

## Data Structures

- **Frequency map** — `dict[int, int]` from byte value to count
- **Custom MinHeap** — array-backed binary heap; `insert` / `extract_min` are `O(log m)`
- **Huffman binary tree** — leaves hold symbols; internal nodes hold combined frequency
- **Code table** — `dict[int, str]` mapping symbols to `'0'`/`'1'` strings for encoding
- **BitWriter / BitReader** — pack and unpack real bits into bytes (MSB-first)

## Bit-Level Encoding

Storing Huffman bits as ASCII characters `"010101"` would expand storage, not compress it — each “bit” would cost a whole byte.

Instead, eight Huffman bits are packed into one output byte. The writer is **MSB-first**: the first bit occupies bit 7. If the final byte is incomplete, unused **least-significant** bits are zero-padded and the padding count is stored in the header so the decoder never treats them as data.

Encoding complexity is **O(total encoded bits)** — proportional to the length of the packed bitstream, not to a separately materialised ASCII bit string.

## File Format

All multi-byte integers are **big-endian**.

```
+----------------------+
| Magic                | 4   b"HUFF"
+----------------------+
| Version              | 1   currently 1
+----------------------+
| Flags                | 1   currently 0
+----------------------+
| Original Size        | 8   uint64
+----------------------+
| Symbol Count (k)     | 2   uint16
+----------------------+
| Frequency Table      | 5 × k  (uint8 symbol + uint32 frequency), sorted by symbol
+----------------------+
| Padding Bits         | 1   0–7 unused LSBs in final payload byte
+----------------------+
| Payload Length       | 8   uint64
+----------------------+
| CRC-32               | 4   uint32 over original uncompressed bytes
+----------------------+
| Compressed Payload   | variable  packed Huffman bits
+----------------------+
```

| Field | Purpose |
|-------|---------|
| Magic | Identify a valid `.huff` file |
| Version / Flags | Forward compatibility |
| Original size | Stop decoding after exactly this many bytes |
| Frequency table | Rebuild the Huffman tree during decompression |
| Padding bits | Ignore unused bits in the last payload byte |
| Payload length | Extract and validate the bitstream |
| CRC-32 | Detect corruption after decode |
| Payload | Packed Huffman bits |

Because tree construction is deterministic for a sorted frequency table, **metadata alone** is enough to reconstruct codes. The original input file is never consulted during decompression.

Empty files use `k = 0`, empty payload, and `CRC32(b"")`.

## Lossless Verification

```
original bytes
  → compress (.huff + CRC-32)
  → decompress (tree from frequencies)
  → assert original == restored   (byte-for-byte)
  → assert CRC32(restored) == stored CRC
```

The decompressor writes output only after size and CRC checks succeed.

## Complexity

Let `n` = number of input bytes and `k` = number of unique symbols (`k ≤ 256`).

| Stage | Complexity |
|-------|------------|
| Frequency analysis | `O(n)` |
| MinHeap insert / extract | `O(log m)` for heap size `m` |
| Tree construction | `O(k log k)` |
| Code generation | `O(k)` (visit ≤ `2k − 1` nodes) |
| Encoding | `O(total encoded bits)` |
| Decoding | `O(total encoded bits)` |

## CLI

```text
python -m src.compressor compress input.txt output.huff
python -m src.compressor decompress output.huff restored.txt
python -m src.compressor info output.huff
```

```text
python -m src.compressor --help
```

Example compress output:

```text
Original size:      900 bytes
Compressed size:    682 bytes
Compression ratio:  0.758
Space savings:      24.2%
Unique symbols:     29
```

`info` prints header fields, CRC-32, and the frequency table without decoding the payload. Compression ratio uses the **full** `.huff` size (header + metadata + payload).

## Benchmarks

Local benchmark (environment-dependent; not a scientific absolute-performance claim).

```text
python benchmarks/run_benchmarks.py
```

Results are written to `benchmarks/results.json`.

| Item | Value |
|------|--------|
| Python | 3.13.5 |
| Platform | Windows-11-10.0.26200-SP0 |
| Machine | AMD64 |
| Runs | 5 per dataset; **median** times reported |
| Size metric | Full `.huff` file including metadata |
| Correctness | CRC verification + byte-for-byte equality required |

Datasets (deterministic): repetitive `AB`, English-like text, mixed punctuation/whitespace, `random.Random(42)` bytes, and the full `0–255` alphabet — each at ~1 KB, 10 KB, 100 KB, and 1 MB.

### Measured results (median of 5 runs)

| Dataset | Size | .huff Size | Ratio | Savings | Compress ms | Decompress ms |
|---------|------|------------|-------|---------|-------------|---------------|
| repetitive_1KB | 1.0 KB | 167 B | 0.163 | 83.7% | 1.26 | 2.93 |
| repetitive_10KB | 10.0 KB | 1.3 KB | 0.129 | 87.1% | 5.57 | 10.21 |
| repetitive_100KB | 100.0 KB | 12.5 KB | 0.125 | 87.5% | 28.01 | 55.59 |
| repetitive_1MB | 1.00 MB | 128.0 KB | 0.125 | 87.5% | 860.94 | 438.08 |
| english_1KB | 1.0 KB | 763 B | 0.745 | 25.5% | 2.81 | 6.16 |
| english_10KB | 10.0 KB | 5.9 KB | 0.587 | 41.3% | 17.81 | 18.13 |
| english_100KB | 100.0 KB | 57.2 KB | 0.572 | 42.8% | 97.46 | 132.22 |
| english_1MB | 1.00 MB | 583.6 KB | 0.570 | 43.0% | 859.74 | 1056.83 |
| mixed_1KB | 1.0 KB | 937 B | 0.915 | 8.5% | 2.86 | 5.69 |
| mixed_10KB | 10.0 KB | 6.8 KB | 0.683 | 31.7% | 16.17 | 15.41 |
| mixed_100KB | 100.0 KB | 66.1 KB | 0.661 | 33.9% | 102.74 | 156.21 |
| mixed_1MB | 1.00 MB | 674.0 KB | 0.658 | 34.2% | 1009.48 | 1257.50 |
| random_1KB | 1.0 KB | 2.2 KB | 2.250 | −125.0% | 4.28 | 6.05 |
| random_10KB | 10.0 KB | 11.3 KB | 1.128 | −12.8% | 17.41 | 40.22 |
| random_100KB | 100.0 KB | 101.3 KB | 1.013 | −1.3% | 146.06 | 211.46 |
| random_1MB | 1.00 MB | 1.00 MB | 1.001 | −0.1% | 1581.91 | 2040.56 |
| all256_1KB | 1.0 KB | 2.3 KB | 2.278 | −127.8% | 5.24 | 7.11 |
| all256_10KB | 10.0 KB | 11.3 KB | 1.128 | −12.8% | 17.53 | 43.32 |
| all256_100KB | 100.0 KB | 101.3 KB | 1.013 | −1.3% | 148.28 | 207.78 |
| all256_1MB | 1.00 MB | 1.00 MB | 1.001 | −0.1% | 4321.61 | 5453.71 |

### Observations

- **Repetitive data** compresses strongly (~0.125 ratio / ~87.5% savings at large sizes).
- **English-like text** compresses moderately (~0.57 ratio / ~43% savings).
- **Mixed text** sits between English and high-entropy (~0.66 at 1 MB).
- **Random / all-256** data often **expands** (ratio > 1); header overhead is most visible on small files.
- Encode/decode time scales with input size; tree construction is cheap vs bit packing for large `n`.

## Testing

```text
pytest
```

**159 tests passing** (as of the final audit run). Coverage includes MinHeap, frequency analysis, tree construction, prefix-free codes, bit I/O (including padding 0–7), file-format corruption cases, encoder/decoder, full compress/decompress round trips, deterministic `.huff` output, property-style byte sequences, CLI subprocess tests, and guardrails against `heapq` / compression-library misuse.

Every round-trip asserts `original_bytes == decompressed_bytes`.

## Limitations

- Classic Huffman is not always optimal (no adaptive or higher-order modelling)
- High-entropy data may expand once metadata is included
- Implementation reads whole files into memory (not streaming)
- Metadata/header overhead matters for tiny inputs
- Not intended to outperform production compressors (zstd, brotli, etc.)

## Future Improvements

Not implemented today:

- Streaming / block-based compression
- Adaptive or canonical Huffman codes
- Richer container options
- Faster I/O paths for very large files

## License / Usage

Educational / portfolio project. Use the CLI above to compress, decompress, or inspect `.huff` archives.
