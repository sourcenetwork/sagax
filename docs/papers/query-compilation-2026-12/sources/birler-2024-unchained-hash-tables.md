https://db.in.tum.de/~birler/papers/hashtable.pdf

Birler, Schmidt, Fent, Neumann. "Simple, Efficient, and Robust Hash Tables for Join Processing". DaMoN 2024. Read from the PDF, 2026-12-01. Companion post: https://cedardb.com/blog/simple_efficient_hash_tables/ (not opened).

Load-bearing facts:
- Abstract: "unchained" table = build-side partitioning + adjacency array (tuples stored contiguously ordered by hash prefix, a directory of offsets) + pipelined probes + Bloom filter tags in the directory + software write-combine buffers. Outperforms open addressing 2x on average on relational queries and chaining and open addressing by up to 20x on graph queries (n:m joins with skew).
- Sec 1: in Umbra "we experimented with a variety of different hash table designs ... we found that a simple hash table design, employing minimal instructions in the hot path, performed better overall."
- Sec 3 / Fig 6: each 64-bit directory entry holds a pointer in the low 48 bits and a 16-bit Bloom filter in the upper 16; a 4-bit tag per tuple comes from a precomputed 2048-entry u16 lookup table (4 KB, one TLB entry). The filter hot path is five instructions (one andn on x86). False positive rate with 4-bit tags about 1/169 at the evaluated load (single-bit tag 1/16).
- Sec 3: hash for integers is two crc32 instructions plus a multiply; about 10 instructions from loading the key to the filtered pointer; "the full xxh3 hash needs about 4x the instructions of our filter" for 8-byte keys.
- Sec 4 / Fig 16 (TPC-H SF100/1000, 2x EPYC 7713): chained and unchained 2x faster on average than Robin Hood open addressing. Umbra 2x faster than HyPer and 6x faster than DuckDB v0.10.1 at SF100 (system comparison, many confounders).
- Sec 5: open addressing handles skew and duplicates poorly; the design relies on the CPU's out-of-order window instead of explicit prefetching ("the CPU automatically schedules the data prefetching without overhead for the hot path").

Critique / hidden assumptions:
- A join build table: built once from a fully materialized build side, then read-only. Not an aggregation table (incremental inserts and updates).
- Depends on 48-bit virtual addresses (upper pointer bits free) and hardware CRC32 (x86 SSE4.2, AArch64 CRC). wasm32 has 32-bit pointers and no CRC instruction; the design must be adapted there.
- Measured inside a compiled engine (Umbra); the low-instruction-count argument matters most when probe code is fused.
