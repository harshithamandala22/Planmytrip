# Algorithmic File Compressor — Complete Understanding Guide

> Personal study notes for this repository. Not a recruiter README.  
> Every technical claim below is checked against the **current** `src/` implementation.

---

## 1. How to use this document

This document is for learning the project from scratch until you can explain and defend it in an SDE interview.

**Recommended learning order**

1. What problem the project solves (§2–3)
2. Huffman coding on paper (§4–5)
3. Project architecture & CLI execution path (§6–7)
4. `HuffmanNode` + frequency analysis (§8–9)
5. Custom `MinHeap` (§10)
6. Tree construction + code generation (§11–12)
7. Bit packing (`BitWriter` / `BitReader`) (§13)
8. Encoder → `.huff` format → decoder (§14–18)
9. Full pipeline, stats, CLI (§19–21)
10. Testing, benchmarks, complexity (§22–24)
11. End-to-end `"aaabbc"` walkthrough (§25)
12. Design decisions + interview Q&A (§26–30)
13. Final mental model (§31)

You should eventually be able to explain:

1. What problem the project solves  
2. Huffman coding  
3. Frequency analysis  
4. `HuffmanNode`  
5. `MinHeap`  
6. Huffman tree construction  
7. Prefix-free codes  
8. `BitWriter` / `BitReader`  
9. Encoder  
10. `.huff` file format  
11. Decoder  
12. Compressor pipeline  
13. CLI  
14. Testing  
15. Benchmarking  

**Study tip:** After each section, open the matching file in `src/` and re-read the real functions. The names in this guide match the code.

---

## 2. Project in one minute

### What does this project do?

It **losslessly compresses and decompresses files** using **Huffman coding** implemented from scratch in Python. No gzip/zlib/bz2/lzma/zipfile compression. A custom MinHeap builds the tree. Bits are packed into real bytes. A custom `.huff` format stores enough metadata to rebuild the tree and verify integrity with CRC-32.

### What goes in / what comes out?

| Direction | Input | Output |
|-----------|-------|--------|
| Compress | Any file (raw bytes) | `.huff` archive |
| Decompress | `.huff` archive | Exact original bytes |
| Info | `.huff` archive | Header + frequency table (no decode) |

### Why Huffman?

Files often have **skewed symbol frequencies** (spaces and `'e'` appear more than `'z'`). Huffman gives frequent symbols **shorter bit codes** and rare symbols **longer codes**, so the average bits per symbol drops — when the distribution is skewed enough to beat header overhead.

### What makes this more than a homework Huffman demo?

- Custom MinHeap (not `heapq`)
- Real **bit packing**, not ASCII `"0101"` strings
- Self-contained **`.huff` format** with frequency metadata
- **Deterministic** tree reconstruction on decompress
- **CRC-32** + size checks before writing output
- CLI, pytest suite, benchmarks with honest expansion cases

### Pipelines

```
INPUT FILE
    ↓
Frequency Analysis
    ↓
Huffman Tree
    ↓
Prefix-Free Codes
    ↓
Bit-Level Encoding
    ↓
Metadata + Payload
    ↓
.HUFF FILE
```

```
.HUFF FILE
    ↓
Read Metadata
    ↓
Rebuild Huffman Tree
    ↓
Read Bits
    ↓
Traverse Tree
    ↓
CRC Verification
    ↓
Original File
```

---

## 3. What problem are we solving?

### Lossless vs lossy

| Kind | Idea | Example |
|------|------|---------|
| **Lossy** | Throw away info humans may not notice | JPEG, MP3 |
| **Lossless** | Recover **exact** original bits | PNG (some modes), ZIP, **this project** |

This project is **lossless**. After decompress:

```text
original_bytes == restored_bytes   # must be True, byte-for-byte
```

Not “looks the same as text.” Not “approximately equal.” Exact bytes — including newlines, UTF-8 multi-byte sequences, and binary.

### Why compression is useful

Smaller files → less disk, less network transfer, faster copies when I/O is the bottleneck.

### The Huffman question

> How can we represent frequently occurring symbols using fewer bits while still decoding unambiguously?

Unambiguous decoding is the hard part. Variable-length codes without a prefix-free property can look like several possible messages. Huffman’s tree structure solves that.

---

## 4. Huffman coding from scratch

Ignore the repo for a moment. Use:

| Symbol | Frequency |
|--------|-----------|
| A | 8 |
| B | 5 |
| C | 3 |
| D | 2 |
| E | 1 |

### Algorithm (same idea as `build_tree` in this project)

1. Make one **leaf** per symbol.  
2. Put all leaves in a **MinHeap** (smallest frequency first).  
3. Extract the two smallest nodes.  
4. Make an **internal** node whose frequency is their sum; children = those two.  
5. Insert the internal node back.  
6. Repeat until one node remains → **root**.  
7. Walk root→leaf: left = `0`, right = `1` → codes.

### Walkthrough matching *this* project’s rules

Leaves are created in **ascending symbol order** with creation IDs `0,1,2,...`:

| Leaf | freq | creation_id | min_symbol |
|------|------|-------------|------------|
| A | 8 | 0 | A |
| B | 5 | 1 | B |
| C | 3 | 2 | C |
| D | 2 | 3 | D |
| E | 1 | 4 | E |

Heap ordering key (same as `heap_key()`):

```text
(frequency, min_symbol_in_subtree, creation_id)
```

**Merge 1:** extract E then D → internal freq 3, left=E, right=D, id=5  
**Merge 2:** extract C then that node → internal freq 6, left=C, right=(E,D), id=6  
**Merge 3:** extract B then that → internal freq 11, left=B, right=…, id=7  
**Merge 4:** extract A then that → root freq 19, left=A, right=…, id=8  

Tree shape produced by the **actual** `build_tree` / `generate_codes` on this table:

```text
            (19)
           /    \
         A:0    (11)
               /    \
             B:10   (6)
                   /   \
                C:110  (3)
                      /   \
                   E:1110  D:1111
```

| Symbol | Code |
|--------|------|
| A | `0` |
| B | `10` |
| C | `110` |
| D | `1111` |
| E | `1110` |

A appears most often → **shortest** code. E and D are rare → **longer** codes. That is the whole point.

> Note: A textbook might draw a slightly different tree if tie-breaking differs. **In interviews, say:** “Any correct Huffman tree is optimal in weighted path length; our project fixes ties so compress and decompress build the **same** tree.”

---

## 5. Why Huffman codes are prefix-free

### Meaning

A code set is **prefix-free** if **no code is a prefix of another**.

### Bad example

```text
A = 0
B = 01
```

Stream `01`: is that `A` then something starting with `1`, or `B`? Ambiguous. The decoder cannot know when A ends.

### Why Huffman trees fix this

Every symbol is a **leaf**. A path ends only at a leaf. You never “stop” on an internal node to emit a symbol. So one leaf’s path cannot be a prefix of another leaf’s path — that would mean one leaf sits on the path to another leaf, which a tree forbids.

```text
        *
       / \
      A   *
         / \
        B   C
```

Codes: A=`0`, B=`10`, C=`11`. None is a prefix of another. Decoder: start at root; follow bits; **when you hit a leaf, emit and restart at root**.

---

## 6. Project architecture

```mermaid
flowchart TB
    CLI["compressor.py CLI / main()"]
    COMP["compress() / decompress()"]
    FREQ["frequency.py"]
    TREE["huffman_tree.py"]
    HEAP["min_heap.py"]
    NODE["node.py"]
    ENC["encoder.py"]
    DEC["decoder.py"]
    BIT["bit_io.py"]
    FMT["file_format.py"]

    CLI --> COMP
    COMP --> FREQ
    COMP --> TREE
    COMP --> ENC
    COMP --> DEC
    COMP --> FMT
    TREE --> HEAP
    TREE --> NODE
    HEAP --> NODE
    ENC --> BIT
    DEC --> BIT
    DEC --> NODE
    FMT --> FREQ
```

| Module | Responsibility |
|--------|----------------|
| `node.py` | `HuffmanNode` fields + `heap_key()` |
| `frequency.py` | `count_frequencies`, `sorted_frequency_items` |
| `min_heap.py` | Custom MinHeap over nodes |
| `huffman_tree.py` | `build_tree`, `generate_codes` |
| `bit_io.py` | `BitWriter`, `BitReader` |
| `encoder.py` | `encode_data` → packed payload |
| `decoder.py` | `decode_data` ← packed payload + tree |
| `file_format.py` | `.huff` read/write + CRC helpers |
| `compressor.py` | Pipeline + CLI |

**Design principle:** Algorithms (heap, tree, bits) stay pure. File I/O and argparse live at the edges in `file_format.py` / `compressor.py`. That keeps the hard parts testable without touching the disk.

---

## 7. Execution order

### Compress: `python -m src.compressor compress input.txt output.huff`

1. **`main()`** (`compressor.py`) parses argparse → `compress` subcommand.  
2. Checks input exists; rejects if output already exists.  
3. Calls **`compress(input, output)`**.

Inside `compress()`:

| Step | Call | In | Out | Why |
|------|------|----|-----|-----|
| Read | `Path.read_bytes()` | path | `bytes` | Whole-file memory model |
| Frequencies | `count_frequencies(data)` | bytes | `dict[int,int]` | Build tree inputs |
| Tree | `build_tree(frequencies)` | freqs | root or `None` | Structure for codes |
| Codes | `generate_codes(root)` | root | `dict[int,str]` | Per-byte bit strings |
| Encode | `encode_data(data, codes)` | bytes + codes | `(payload, padding_bits)` | Real packed bits |
| CRC | `compute_crc32(data)` | original bytes | `uint32` | Integrity later |
| Write | `write_huff_file(...)` | meta + payload | `.huff` on disk | Self-contained archive |
| Stats | file size / ratios | — | `CompressionStats` | CLI printing |

### Decompress: `python -m src.compressor decompress output.huff restored.txt`

1. **`main()`** → `decompress()`.  
2. **`read_huff_file`** validates magic/version/tables/payload length.  
3. **`build_tree(huff.frequencies)`** — **same algorithm as compress**, no original file.  
4. **`decode_data(payload, padding_bits, root, original_size)`**.  
5. Check `len(decoded) == original_size`.  
6. **`verify_crc32(decoded, huff.crc32)`**.  
7. **Only then** `write_bytes(decoded)`.  
8. Return `DecompressionStats`.

If CRC or decode fails, **no misleading output file** is written (CLI also refuses to overwrite an existing path).

---

## 8. `node.py` — `HuffmanNode`

### Fields

| Field | Role |
|-------|------|
| `symbol` | Byte `0–255` on leaves; `None` on internal nodes |
| `frequency` | Count for leaf, or sum of children for internal |
| `left` / `right` | Children (`0` / `1` edges); both `None` ⇒ leaf |
| `min_symbol_in_subtree` | Smallest symbol under this node (tie-break) |
| `creation_id` | Monotonic id assigned when the node is created |

### Methods / properties

- **`is_leaf`**: `left is None and right is None`  
- **`heap_key()`**: `(frequency, min_symbol_in_subtree, creation_id)`  
- **`__lt__`**: compares `heap_key()` (MinHeap also calls `heap_key()` via `_precedes`)

### Why no symbol on internal nodes?

Internal nodes only combine subtrees. Only leaves correspond to actual bytes in the file.

### Why `min_symbol_in_subtree`?

When two nodes share the same frequency, the heap needs a total order. Using the minimum symbol in each subtree makes ordering **stable and reconstructible** from frequencies alone (because the same merges happen on decompress).

Leaf: min = its symbol.  
Internal: min = `min(left.min_symbol_in_subtree, right.min_symbol_in_subtree)` (constructor does this).

### Why `creation_id`?

Final tie-break when frequency **and** min_symbol match (e.g. two internal nodes). IDs are assigned in order: leaves first (sorted by symbol), then each new parent. Same frequency table ⇒ same ID sequence ⇒ same heap decisions.

### Why deterministic ordering matters

Compress builds tree A from data. Decompress builds tree B from the **stored frequency table**. Codes are never stored. If A ≠ B, bitstreams decode to garbage. Deterministic keys make A == B.

### Equal-frequency example

Leaves `x,y,z` each freq 4, created in symbol order with ids 0,1,2. First merge takes `x` then `y` (same freq → smaller symbol / earlier id wins). Shape is fixed; decompress repeats it.

---

## 9. `frequency.py`

### `count_frequencies(data: bytes) -> dict[int, int]`

```text
b"aab"  →  {97: 2, 98: 1}
```

Loop each byte, increment. Missing bytes are omitted. Empty input → `{}`.

### Why raw bytes, not `str` / UTF-8 decode?

A file is a sequence of bytes. `"café"` is multiple UTF-8 bytes (`é` → `0xC3 0xA9`). Counting Unicode code points would break binary files and mismatch on-disk bytes. **Byte frequencies** keep the compressor binary-safe.

### `sorted_frequency_items(frequencies)`

Returns `(symbol, freq)` pairs sorted by **symbol ascending**. Used when writing the `.huff` frequency table so the on-disk order does not depend on dict iteration order.

---

## 10. `min_heap.py` — binary heap from scratch

### Idea

A **min-heap** is a binary tree stored in an array where each parent is ≤ its children. The **minimum** is always at index `0`.

### Array indexing (0-based, as in this code)

```text
parent(i)     = (i - 1) // 2
left_child(i) = 2*i + 1
right_child(i)= 2*i + 2
```

### Operations in this project

| Method | What it does |
|--------|----------------|
| `insert` | append, then `_sift_up` |
| `extract_min` | take index 0, move last to root, `_sift_down` |
| `peek` | return `_data[0]` without remove |
| `is_empty` / `size` | obvious |

**`_sift_up`:** while node precedes its parent, swap upward.  
**`_sift_down`:** while a child precedes the node, swap with the smaller child.

**`_precedes(a, b)`:** `a.heap_key() < b.heap_key()` — **not** raw frequency alone.

Empty `peek` / `extract_min` → `IndexError`.

### Why a heap for Huffman?

Each step needs the **two smallest** current trees. Naive “scan the list” is slower. Heap extract is `O(log m)` for heap size `m`.

| Op | Complexity |
|----|------------|
| insert | `O(log m)` |
| extract_min | `O(log m)` |
| peek | `O(1)` |

For Huffman, `m` is at most about `2k` during construction, `k ≤ 256`.

### Why not `heapq`?

Requirement of the project: demonstrate a real heap. `heapq` would hide sift-up/down. Tests and README call this out; `tests/test_guardrails.py` asserts `heapq` is not imported in `min_heap.py` / `huffman_tree.py`.

---

## 11. `huffman_tree.py` — `build_tree`

### Steps (actual code)

1. If `frequencies` empty → return `None`.  
2. Validate positive freqs and symbols in `0..255`.  
3. Create leaves in **sorted symbol order** with increasing `creation_id`.  
4. Insert all into `MinHeap`.  
5. If only one leaf → return it (no internal node).  
6. While heap size > 1:  
   - `left = extract_min()`  
   - `right = extract_min()`  
   - parent freq = sum; `left`/`right` as children; new `creation_id`  
   - insert parent  
7. Return last remaining node.

### Why `left = first extract`, `right = second`?

No reordering afterward. Same extracts ⇒ same child placement ⇒ same codes (`0` left / `1` right).

### Invariants

- Internal frequency = left + right  
- Every original symbol appears once as a leaf  
- For `k > 0` symbols: **`2k − 1` nodes** (k leaves + k−1 internals); for `k == 1`: just 1 leaf  

### Edge cases

| Case | Behavior |
|------|----------|
| Empty `{}` | `None` |
| One symbol | Single leaf root |
| Two symbols | One internal root, two leaves |
| Equal frequencies | Tie-break via heap key |

---

## 12. `generate_codes(root)`

### DFS

- `None` → `{}`  
- Single leaf → `{symbol: "0"}` (no edges; conventional 1-bit code so encoding can emit bits)  
- Otherwise walk: left appends `"0"`, right appends `"1"`; at leaf store `prefix`

### Depth ↔ length

Deeper leaf ⇒ longer code. Huffman tends to bury rare symbols deeper.

Codes are **not hardcoded** — only derived from the tree built for this frequency table.

---

## 13. `bit_io.py` — bit packing (critical)

### Why not store `"01011010"` as a Python `str`?

Each character `'0'`/`'1'` is stored as a character (at least one byte in a Python str/bytes object if you wrote them as ASCII). Eight “bits” as text ≈ **8 bytes**. Real packing puts eight bits in **1 byte**. Without packing, “Huffman” can make files *larger*.

### MSB-first (this project)

First bit written becomes bit 7 of the byte (most significant). Unused bits on a partial final byte are **zero-padded on the right (LSBs)**.

### `BitWriter` internals

- `_current`: accumulating integer  
- `_bits_in_current`: how many bits are in `_current` (0–7 mid-byte)  
- `_bytes`: completed byte values  

`write_bit(bit)`:

```text
_current = (_current << 1) | bit
_bits_in_current += 1
if _bits_in_current == 8:
    append _current; reset
```

`write_bits("101")` → three `write_bit` calls.

`finalize()`:

- If leftover bits: `padding = 8 - bits_in_current`, shift left by `padding` (zeros enter LSBs), append byte  
- Return `(bytes(...), padding_bits)`  
- Idempotent; writing after finalize → `RuntimeError`

### Concrete example from tests / comments

Bits `1011001` (7 bits):

```text
1011001 + pad 0 → 10110010 = 0b10110010 = 0xB2
padding_bits = 1
```

Nine bits `101100101`:

```text
byte0 = 10110010
byte1 = 1 + seven 0 pads → 10000000
padding = 7
```

Empty stream: `b""`, padding `0`.

### `BitReader`

- `valid_bits = len(payload)*8 - padding_bits`  
- `read_bit`: take bit at `_index`, MSB of that byte first:  
  `(payload[byte_index] >> (7 - bit_offset)) & 1`  
- Past valid bits → `IndexError`  
- Padding bits are **not** readable  

Same convention as the writer ⇒ round-trip of bit strings works.

---

## 14. `encoder.py` — `encode_data`

```text
for byte in data:
    writer.write_bits(codes[byte])
return writer.finalize()
```

- Empty data → `(b"", 0)` without needing codes  
- Non-empty with missing code → `EncodeError`  
- **Incremental** writes: never builds one giant `"0101..."` string in memory  

Returns `(payload: bytes, padding_bits: int)`.

---

## 15. `.huff` file format (`file_format.py`)

All multi-byte integers are **big-endian** (`struct` formats `>I`, `>Q`, `>H`, `>B`, frequency `>BI`).

```text
+----------------------+
| Magic                | 4  b"HUFF"
+----------------------+
| Version              | 1  must be 1
+----------------------+
| Flags                | 1  must be 0
+----------------------+
| Original Size        | 8  uint64
+----------------------+
| Symbol Count k       | 2  uint16
+----------------------+
| Frequency Table      | 5×k  (symbol uint8 + freq uint32), sorted by symbol
+----------------------+
| Padding Bits         | 1  0–7
+----------------------+
| Payload Length       | 8  uint64
+----------------------+
| CRC-32               | 4  of ORIGINAL uncompressed bytes
+----------------------+
| Payload              | packed Huffman bits
+----------------------+
```

### Why each field exists

| Field | Why |
|-------|-----|
| Magic | Reject random files quickly |
| Version / Flags | Future format changes; currently strict |
| Original size | Decoder emits exactly this many bytes; ignores padding |
| k + frequency table | Rebuild Huffman tree |
| Padding bits | Know valid bits in last payload byte |
| Payload length | Exact payload slice; detect truncation/trailing junk |
| CRC-32 | Catch silent wrong decodes / corruption |
| Payload | The compressed bits |

### Validation highlights

- Wrong magic/version/flags  
- Truncated header / frequency table  
- Duplicate / unsorted symbols  
- Freq sum must equal `original_size`  
- Empty file: k=0, empty payload, padding 0, CRC of `b""`  
- Soft size ceiling `MAX_REASONABLE_SIZE` against absurd metadata  

APIs: `write_huff_file` / `read_huff_file`, `serialize_huff` / `deserialize_huff`, `compute_crc32` / `verify_crc32`, dataclass `HuffFileData`.

### Why frequencies are enough to rebuild the tree

Same input frequencies + same `build_tree` algorithm (sorted leaf creation, same heap key, same left/right extract order) ⇒ **identical tree** ⇒ identical codes. Codes themselves are not stored.

---

## 16. Deterministic tree reconstruction (interview gold)

**Compress**

```text
data → count_frequencies → build_tree → tree A → generate_codes → encode
         ↘ write frequency table into .huff
```

**Decompress**

```text
.huff → read frequencies → build_tree → tree B → decode with BitReader
```

**Why A == B**

1. Frequency multiset is identical (stored sorted, validated).  
2. Leaves created in ascending symbol order with the same `creation_id` sequence.  
3. Heap compares `(freq, min_symbol, creation_id)` identically.  
4. `left`/`right` = first/second `extract_min` every time.  

**If ties were unstable** (e.g. pointer addresses, random, dict order): A and B could differ; same bit payload would decode incorrectly even with a perfect CRC of the *wrong* bytes if you were unlucky — or more typically CRC fails / garbage. Determinism is what makes “store frequencies only” safe.

---

## 17. CRC-32

### What it is

A 32-bit checksum (cyclic redundancy check). Fast fingerprint of a byte string. Not encryption; not compression.

### In this project

```text
crc = zlib.crc32(original) & 0xFFFFFFFF   # compute_crc32
# stored in .huff header
verify_crc32(decoded, stored)             # raises HuffFormatError on mismatch
```

`zlib` is imported **only** for `crc32` — guardrail tests forbid `zlib.compress` and other compressors.

### Why still use CRC if we have `original_size`?

`original_size` stops the decoder after N symbols. A corrupted bitstream can still produce **N wrong bytes**. CRC catches that. Size alone does not.

---

## 18. `decoder.py` — `decode_data`

### Multi-symbol

```text
node = root
while len(out) < original_size:
    bit = reader.read_bit()
    node = node.left if bit == 0 else node.right
    if node.is_leaf:
        out.append(node.symbol)
        node = root
```

Stops at **`original_size`**, not “until bits exhausted.” Padding bits are never consumed as symbols because decoding stops first (and `BitReader` wouldn’t expose them as valid bits beyond `valid_bits` anyway for trailing pad).

### Single-symbol (`root.is_leaf`)

Code is `"0"`. Read `original_size` bits; each must be `0`; emit the symbol that many times. Does **not** try to walk left/right children (there are none).

### Empty

`original_size == 0` → require empty payload and padding 0 → `b""`.

### Errors

Premature end of stream, missing children, non-zero bit in single-symbol stream → `DecodeError`.

---

## 19. `compressor.py` pipeline

### `compress`

```text
read_bytes
→ count_frequencies
→ build_tree
→ generate_codes
→ encode_data
→ compute_crc32
→ write_huff_file
→ CompressionStats (full .huff size on disk)
```

### `decompress`

```text
read_huff_file
→ build_tree(frequencies)
→ decode_data
→ len check
→ verify_crc32
→ write_bytes   # only after checks
→ DecompressionStats
```

**Atomic-ish safety:** failed validation ⇒ no write of restored content.

Memory model: entire file in RAM (documented limitation).

---

## 20. Compression statistics

`CompressionStats`:

- `original_size`  
- `compressed_size` — **entire `.huff` file** (header + table + payload), not payload alone  
- `compression_ratio` = compressed / original (`None` if original is 0)  
- `space_savings_percent` = `(1 - ratio) * 100`  
- `unique_symbols`  

If compressed ≥ original, the code reports it honestly (negative savings).

### Actual benchmark patterns (`benchmarks/results.json`)

| Data kind | Behavior |
|-----------|----------|
| Highly repetitive (`AB`…) | Strong compression (~0.125 ratio at large sizes) |
| English-like | Moderate (~0.57) |
| Mixed punctuation/whitespace | Moderate (~0.66) |
| Random / all 256 bytes | Often **expands** (ratio > 1), especially tiny files |

Header overhead hurts small/high-entropy inputs. That is expected for textbook Huffman + metadata.

---

## 21. CLI

| Command | Role |
|---------|------|
| `compress INPUT OUTPUT` | Run `compress()`, print stats |
| `decompress INPUT OUTPUT` | Run `decompress()`, print stats + CRC passed |
| `info INPUT` | `inspect_huff()` — header + frequency table, **no payload decode** |

- Success exit code `0`  
- User/format/decode errors → stderr `error: ...`, non-zero, **no traceback** for those cases  
- Refuses to overwrite existing outputs  

`info` only needs metadata already in the file.

---

## 22. Testing strategy

Conceptual groups (files under `tests/`):

| Area | File(s) | What they protect |
|------|---------|-------------------|
| Node | `test_node.py` | fields, heap_key order |
| Frequency | `test_frequency.py` | counts, UTF-8 as bytes, sorted items |
| MinHeap | `test_min_heap.py` | insert/extract, ties, empty errors |
| Tree | `test_huffman_tree.py` | shape invariants, `2k−1`, determinism |
| Codes | `test_huffman_codes.py` | prefix-free, path match, single `"0"` |
| Bit I/O | `test_bit_io.py` | real packed bytes, padding 0–7, Huffman bits round-trip |
| Format | `test_file_format.py` | layout, CRC, corruption |
| Encoder/Decoder | `test_encoder.py`, `test_decoder.py` | pack/unpack logic |
| Pipeline | `test_compressor.py` | many round-trips, CRC/payload corruption, padding 0–7 via compress |
| CLI | `test_cli.py` | subprocess `python -m src.compressor` |
| Properties | `test_round_trip_properties.py` | many deterministic byte patterns |
| Guardrails | `test_guardrails.py` | no `heapq` / no compress libs |

**Most important invariant**

```text
original_bytes == decompressed_bytes
```

Also: deterministic identical `.huff` bytes for the same input; corruption → failure and no bad output file.

---

## 23. Benchmarking

`benchmarks/run_benchmarks.py`:

- Datasets: repetitive, english, mixed, random (`Random(42)`), all256  
- Sizes ~1KB, 10KB, 100KB, 1MB  
- 5 runs → **median** compress/decompress ms  
- Requires CRC + byte equality or abort  
- Writes `benchmarks/results.json`  
- Optional stage timings via public APIs (frequency/tree/codes/encode/decode) without changing production code  

Results are **machine-dependent**. Do not memorize timings as universal facts; memorize **relative** behavior (repetitive ≪ random).

---

## 24. Complexity analysis

Let:

- `n` = input byte count  
- `k` = unique symbols (`k ≤ 256` for bytes)  
- Total encoded bits ≈ `n · L` where `L` is average code length  

| Stage | Complexity | Why |
|-------|------------|-----|
| Frequency analysis | `O(n)` | One pass |
| Heap insert/extract | `O(log m)` | Sift height |
| Tree construction | `O(k log k)` | ~2k heap ops, m = O(k) |
| Code generation | `O(k)` | Visit O(k) nodes |
| Encoding | `O(total encoded bits)` | Each bit written once |
| Decoding | `O(total encoded bits)` | Each bit read once |

`k ≤ 256` because a byte has 256 possible values; the frequency map never needs more keys than that for this alphabet.

---

## 25. End-to-end example: `"aaabbc"`

Verified against the live code.

### 1. Original bytes

```text
b"aaabbc"   # 6 bytes: a a a b b c
```

### 2. Frequency table

```text
a (97): 3
b (98): 2
c (99): 1
```

### 3. Leaves (sorted by symbol, ids 0..2)

```text
a freq=3 id=0
b freq=2 id=1
c freq=1 id=2
```

### 4. Merges

1. extract `c`, `b` → internal freq=3, left=c, right=b, id=3  
2. extract `a`, that internal → root freq=6, left=a, right=(c,b), id=4  

### 5. Tree

```text
        (6)
       /   \
     a:0   (3)
          /   \
       c:10   b:11
```

### 6. Codes

| Symbol | Code |
|--------|------|
| a | `0` |
| c | `10` |
| b | `11` |

### 7. Encoded bit sequence for `aaabbc`

```text
a a a b  b  c
0 0 0 11 11 10
→ 000111110   (9 bits)
```

### 8. Bit packing

```text
00011111 | 0 + 7 zero pads
0x1F     | 0x00
padding_bits = 7
```

### 9. Metadata (conceptual)

- Magic `HUFF`, version 1, flags 0  
- original_size = 6  
- k = 3; frequencies a:3, b:2, c:1 (sorted)  
- padding = 7  
- payload_length = 2  
- CRC-32 = `compute_crc32(b"aaabbc")` → `0x9D81954E`  
- payload = `b"\x1f\x00"`  

### 10. Decompression

1. Read frequencies → `build_tree` → **same tree**  
2. BitReader on payload with padding 7  
3. Walk: `0`→a, `0`→a, `0`→a, `11`→b, `11`→b, `10`→c  
4. Stop at 6 symbols  
5. CRC matches → write `aaabbc`  

### 11. Equality

```text
b"aaabbc" == restored
```

Use this example in interviews to walk the whole stack in ~2 minutes.

---

## 26. Why each design decision exists

| Decision | Why? |
|----------|------|
| Custom MinHeap | Prove heap mechanics; interviewable; no hidden `heapq` |
| Deterministic tie-break | Compress/decompress trees must match without storing codes |
| Sorted frequency metadata | Deterministic on-disk format + stable leaf creation order |
| Raw bytes | Binary-safe; UTF-8 is just bytes |
| MSB-first packing | Simple mental model; easy to hex-dump |
| Padding metadata | Last byte may be partial; decoder must ignore unused bits |
| `original_size` | Know when to stop emitting symbols |
| Frequency-table metadata | Rebuild tree; smaller/simpler than serializing full tree |
| CRC-32 | Detect wrong N-byte outputs / corruption |
| Custom `.huff` | Self-contained teaching format |
| Validate before write | Don’t leave corrupt “restored” files |
| No `heapq` | Project requirement / learning clarity |
| No gzip/zlib **compression** | Algorithms are the point; zlib only for CRC |

---

## 27. Common interview questions (25+)

### Huffman / algorithms

**Q1. Why Huffman coding?**  
*Tests:* motivation.  
*Know:* variable-length codes by frequency.  
*Answer:* Frequent symbols get shorter codes to reduce average bits/symbol for skewed data; tree ensures prefix-free decoding.

**Q2. Why are Huffman codes prefix-free?**  
*Tests:* correctness.  
*Know:* leaves only.  
*Answer:* Symbols sit only at leaves; one leaf path can’t be prefix of another or a leaf would lie on another path.

**Q3. Why use a MinHeap?**  
*Tests:* data structure choice.  
*Answer:* Each step needs two minima; heap gives `O(log k)` extract vs scanning.

**Q4. Why not sort the list every merge?**  
*Answer:* Repeated full sorts are `O(k² log k)`-ish worse asymptotics; heap reuses structure.

**Q5. Complexity of tree build?**  
*Answer:* `O(k log k)` with `k` symbols.

**Q6. Is Huffman always optimal?**  
*Answer:* Optimal among prefix codes for **known independent symbol frequencies**. Not optimal vs dictionary methods (LZ77), context models, or when frequencies unknown/streaming without adaptation.

### Data structures

**Q7. Why custom MinHeap instead of `heapq`?**  
*Answer:* Demonstrate sift-up/down; project constraint; same asymptotics.

**Q8. What is `heap_key`?**  
*Answer:* `(frequency, min_symbol_in_subtree, creation_id)` total order for determinism.

**Q9. Why `creation_id`?**  
*Answer:* Break remaining ties so two builds assign children identically.

**Q10. Why `2k−1` nodes?**  
*Answer:* k leaves; each merge removes 2 adds 1 ⇒ k−1 internals.

### Binary / files

**Q11. How are bits stored?**  
*Answer:* `BitWriter` shifts into a byte MSB-first; eight bits → one byte; pad LSBs.

**Q12. What is padding?**  
*Answer:* Unused LSB zeros in the last payload byte; count stored in header.

**Q13. Why store `original_size`?**  
*Answer:* Stop after N symbols; don’t interpret padding as data.

**Q14. Why can compressed files grow?**  
*Answer:* Near-uniform data ≈ 8 bits/symbol already; plus header/frequency table overhead.

**Q15. Why read bytes not text?**  
*Answer:* Files are bytes; decoding as UTF-8 would break binary and mis-count.

### System / format

**Q16. Why store frequencies instead of the tree?**  
*Answer:* Compact; `build_tree` is deterministic ⇒ same tree recovered.

**Q17. How does decompress reconstruct the tree?**  
*Answer:* Read frequency table → `build_tree` with same rules as compress.

**Q18. Why CRC-32?**  
*Answer:* Detect corruption / wrong decode; not used to compress.

**Q19. What if `.huff` is corrupted?**  
*Answer:* Format validation, decode errors, or CRC mismatch → error; no trusted output write.

**Q20. Empty file? Single symbol?**  
*Answer:* Empty: empty table/payload. Single symbol: leaf root, code `"0"`, N zero-bits.

### Testing / project

**Q21. How do you guarantee lossless recovery?**  
*Answer:* Round-trip byte compare + CRC; large pytest matrix including UTF-8 and all 256 values.

**Q22. What would you change for huge files?**  
*Answer:* Streaming/block processing; avoid holding all bytes; maybe memory-map.

**Q23. How would streaming work?**  
*Answer:* Block Huffman or adaptive Huffman; need per-block tables or updates; format changes.

**Q24. Canonical Huffman?**  
*Answer:* Store code lengths only; smaller headers; standard reconstruction rules.

**Q25. Parallelize?**  
*Answer:* Independent blocks in parallel; frequency pass can shard then merge counts; encode parallel per block with care for format.

**Q26. Limitations of this implementation?**  
*Answer:* Memory-based; static Huffman; header overhead; not competitive with zstd/brotli; Python bit loops slower than native.

**Q27. Why left = first extract?**  
*Answer:* Fixes code bits; any consistent rule works if compress=decompress.

---

## 28. “Explain this code to me” — open these

### `node.py`
- **`HuffmanNode`**: tree node  
- **`heap_key`**: comparison tuple  
- **`is_leaf`**: no children  

### `min_heap.py`
- **`insert` / `_sift_up`**: bubble smaller keys up  
- **`extract_min` / `_sift_down`**: restore heap after remove  
- **`_precedes`**: uses `heap_key()`  

### `frequency.py`
- **`count_frequencies`**: bytes → counts  
- **`sorted_frequency_items`**: stable metadata order  

### `huffman_tree.py`
- **`build_tree`**: heap merges → root  
- **`generate_codes`**: DFS paths  

### `bit_io.py`
- **`BitWriter.write_bit` / `finalize`**: pack + pad  
- **`BitReader.read_bit`**: unpack with valid-bit limit  

### `encoder.py` / `decoder.py`
- **`encode_data`**: codes → payload  
- **`decode_data`**: payload + tree → bytes  

### `file_format.py`
- **`write_huff_file` / `read_huff_file`**: binary layout  
- **`compute_crc32` / `verify_crc32`**: integrity  

### `compressor.py`
- **`compress` / `decompress`**: orchestration  
- **`main`**: CLI  

For each: state **input**, **output**, **invariant** (e.g. heap property, prefix-free codes, CRC match), and **why it exists**.

---

## 29. Resume claim mapping

### Claim 1  
*Implemented lossless file compression using Huffman coding, custom MinHeap, binary trees, and frequency analysis.*

| | |
|--|--|
| Files | `frequency.py`, `min_heap.py`, `node.py`, `huffman_tree.py`, `compressor.py` |
| Functions | `count_frequencies`, `MinHeap.*`, `build_tree`, `compress` |
| Tests | `test_frequency`, `test_min_heap`, `test_huffman_tree`, `test_compressor`, properties |
| Explain | Full compress path + why heap + lossless meaning |

### Claim 2  
*Generated prefix-free variable-length codes and performed bit-level encoding for efficient binary storage.*

| | |
|--|--|
| Files | `huffman_tree.py` (`generate_codes`), `bit_io.py`, `encoder.py` |
| Functions | `generate_codes`, `BitWriter`, `encode_data` |
| Tests | `test_huffman_codes`, `test_bit_io` (incl. `0b10110010`), `test_encoder` |
| Explain | Prefix-free + why ASCII bits don’t compress + MSB packing |

### Claim 3  
*Designed a custom `.huff` format with frequency metadata for deterministic Huffman tree reconstruction and CRC-32–verified byte-exact recovery.*

| | |
|--|--|
| Files | `file_format.py`, `decoder.py`, `compressor.decompress` |
| Functions | `write_huff_file`, `read_huff_file`, `build_tree` on decompress, `verify_crc32` |
| Tests | `test_file_format`, corruption tests, round-trips, CLI |
| Explain | Why frequencies ⇒ same tree; CRC vs size alone |

---

## 30. What you must know before an interview

### LEVEL 1 — Must know
- [ ] Lossless vs lossy  
- [ ] Huffman merge algorithm on paper  
- [ ] Prefix-free property  
- [ ] MinHeap insert/extract mentally  
- [ ] `heap_key` tie-break  
- [ ] `build_tree` + `generate_codes`  
- [ ] Bit packing + padding  
- [ ] Frequency metadata reconstruction  
- [ ] Decode loop + `original_size`  
- [ ] CRC role  
- [ ] Round-trip invariant  
- [ ] Complexities in terms of `n`, `k`  
- [ ] `"aaabbc"` end-to-end story  

### LEVEL 2 — Should know
- [ ] Exact `.huff` field layout  
- [ ] Empty / single-symbol / equal-frequency cases  
- [ ] CLI commands and error behavior  
- [ ] Why compressed size includes header  
- [ ] Benchmark qualitative results  
- [ ] Test categories  

### LEVEL 3 — Good to know
- [ ] Canonical Huffman  
- [ ] Adaptive Huffman  
- [ ] Streaming / block design  
- [ ] Comparison to LZ77 / zstd (high level)  
- [ ] Python performance limits of bit loops  

---

## 31. Final mental model

```text
FREQUENCIES
    ↓
MINHEAP
    ↓
HUFFMAN TREE
    ↓
CODES
    ↓
BITS
    ↓
.HUFF
```

```text
.HUFF
    ↓
METADATA
    ↓
SAME TREE
    ↓
BITS
    ↓
BYTES
    ↓
CRC
    ↓
ORIGINAL
```

In words: measure which bytes are common; use a heap to grow an optimal prefix tree; turn paths into codes; pack those codes into real bits; store the frequency recipe plus checksum in a custom file. To restore, cook the **same** tree from the recipe, read bits, walk to leaves, verify the fingerprint, and you have the original file back — exactly.

When stuck in an interview, restart from this diagram, then zoom into whichever box they ask about.

---

*End of guide. Re-open the matching `src/*.py` file after each study session and re-derive one example by hand.*
