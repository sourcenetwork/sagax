https://duckdb.org/2022/03/07/aggregate-hashtable
https://duckdb.org/docs/stable/internals/overview

DuckDB `PerfectAggregateHashTable` and `RadixPartitionedHashTable` design notes.

Load-bearing facts:
- When column statistics or runtime value bounds establish a small dense integer key range (or small dictionary/fixed-width domain), DuckDB uses `PerfectAggregateHashTable`: direct array indexing `key - min` with no hash computation, no linear probing, and no key comparison.
- General hash aggregation uses thread-local linear-probing hash tables over radix-partitioned fixed-size row pages (`RadixPartitionedHashTable`), keeping group keys and packed accumulator states adjacent in memory and spilling partitions without pointer rewrites.
- DuckDB pairs multiple aggregates in a single row layout so updating `COUNT`, `SUM`, and `AVG` on the same group touches one cache line per row.

Critique / relevance to SAGAX:
- SAGAX's `GroupTable` already uses spillable pages with explicit `RowAddr` addressing, but lacks (1) an adaptive direct-array fast path for bounded dense integer keys, (2) inline single-key comparison in the hash directory, and (3) `Sum`/`Avg` CSE + packed state updates.
