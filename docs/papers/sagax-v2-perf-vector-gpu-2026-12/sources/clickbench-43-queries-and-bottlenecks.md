https://benchmark.clickhouse.com/
https://github.com/ClickHouse/ClickBench

ClickBench (ClickHouse Analytics Benchmark): 43 queries over the 100M-row, 105-column `hits` table.

Load-bearing facts:
- Dataset: single wide flat table `hits` with 99,997,497 rows (~100M) and 105 columns (integers, timestamps, dates, high-cardinality and low-cardinality strings), intentionally testing scan/filter/aggregation/sort/string bottlenecks without multi-table joins.
- Key query families among the 43 queries (Q0-Q42):
  - Global & filtered counts/sums/averages (Q0-Q2, Q6, Q7, Q37-Q42): heavily exercise `all_valid` fast paths, page min/max zone-map skipping, and dictionary/RLE scan decoding.
  - Global `COUNT(DISTINCT UserID)` (~17M distinct values, Q3-Q5) and grouped `COUNT(DISTINCT UserID)` (Q8-Q9, Q11, Q13, Q28): require scalable external/partitioned distinct sets beyond 4 MiB RAM caps.
  - Empty-string and length filters (`WHERE SearchPhrase <> ''`, >90% empty, Q10-Q19, Q30): solvable purely from Arrow `offsets[i+1] == offsets[i]` without touching string payload bytes.
  - Substring filters (`WHERE URL LIKE '%google%'`, `NOT LIKE`, Q20-Q27): bottlenecked by naive byte-by-byte substring scans unless accelerated with SIMD two-byte `contains`.
  - High-cardinality `GROUP BY` (`UserID`, `SearchPhrase`, `URL`, `Title`, `WatchID`) + `ORDER BY c DESC LIMIT 10`: requires radix-partitioned spillable `GroupTable` + inline prefix/key comparison + streaming `GroupTable -> BoundedTopK`.
  - String/timestamp `ORDER BY Title/EventTime LIMIT 10 OFFSET 1000` (Q25-Q27): requires `StringView`/`LentOffsets` 8-byte prefix rank-gate in `TopK`.

Critique / relevance to SAGAX:
- Exposes three concrete bottlenecks in `master` (`18b3278`): (1) `CountDistinct` hard-fails above ~4 MiB (`docs/decs/performance-conformance_DECS.md:138`), (2) `contains` (`crates/sagax-simd/src/text.rs:99-113`) is a scalar 1-byte loop, and (3) `GroupTable` lacks dictionary direct-indexing and radix-partitioned high-cardinality spillability.
