https://ir.cwi.nl/pub/33316/33316.pdf
(Local copy summary also in ../query-compilation-2026-12/sources/kuiper-2023-rows-made-for-sorting.md)

Kuiper, Muehleisen. "These Rows Are Made for Sorting and That's Just What We'll Do". IEEE ICDE 2023.

Load-bearing facts:
- Sorting contiguous 8-byte aligned row buffers with normalized order-preserving prefix keys beats pure columnar sorting even when converting columns to rows and back.
- Fixed-length radix sort (LSD for keys <= 4B, MSD otherwise) on normalized keys avoids data-dependent branch mispredictions on uniform/random distributions; falls back or switches to comparison sort on low-cardinality/skewed runs.
- Precompiled fixed-size `memcmp`/`memcpy` beats dynamic lengths (x86 `memcmp` <=16B ~5% faster; ARM `memcpy` <=8B 121% faster).
- Sorting by 4 key columns slows row-based engines (DuckDB/HyPer) ~1.5x vs 3x-4x for purely columnar sorts (MonetDB/ClickHouse).

Critique / relevance to SAGAX:
- Radix sort uses 2x key buffer memory (must be charged to `Ledger`).
- Directly explains why SAGAX's current `ExternalSort` (per-row `Vec<ScalarValue>`, `sort_key: Vec<u8>`, `tie_key: Vec<u8>`) is 5.4x slower than DataFusion on `sort`: replacing per-row heap allocations with `(prefix_u64, RowAddr)` + 8-bit radix sort over `KeptStore` eliminates ~80M heap allocations at 20M rows.
