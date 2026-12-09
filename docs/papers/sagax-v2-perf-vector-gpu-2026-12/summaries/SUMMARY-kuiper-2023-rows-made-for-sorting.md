# SUMMARY-kuiper-2023-rows-made-for-sorting

Claim: Row-formatted sorting with normalized prefix keys and radix sort beats columnar sorting and comparison sorts on uniform/large keys, matching or beating compiled engines from an interpreted vectorized engine.

Method: IEEE ICDE 2023 paper comparing DuckDB, HyPer, Umbra, MonetDB, and ClickHouse across key types and multi-column sorts.

Result: Encoding `(prefix_key, row_addr)` into 8-byte aligned row buffers and running LSD/MSD radix sort removes branch mispredictions (with 2x key buffer memory); fixed-size precompiled compare/copy primitives outperform dynamic lengths (up to 121% on ARM).

Evidence tier: 1 (peer-reviewed IEEE ICDE 2023 paper).

Performance: Eliminates per-row heap allocations and comparison branch mispredictions that currently make SAGAX `sort` 5.4x slower than DataFusion.

Correctness: Requires tie-breaking colliding string prefixes against full values in `KeptStore` and charging the 2x radix scratch buffer to `Ledger`.

Relevance: Blueprint for SAGAX Phase 5 (`KeptStore`-backed `ExternalSort` + 8-bit LSD/MSD radix sort).
