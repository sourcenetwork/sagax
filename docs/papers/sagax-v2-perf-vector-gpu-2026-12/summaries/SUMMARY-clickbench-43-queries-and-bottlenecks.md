# SUMMARY-clickbench-43-queries-and-bottlenecks

Claim: Passing and leading ClickBench (43 queries, 99,997,497 rows, 105 columns) requires scalable `COUNT(DISTINCT)` beyond 4 MiB, SIMD substring search, zero-data `<> ''` offset checks, dictionary/RLE direct execution, page zone maps, and high-cardinality spillable `GroupTable`.

Method: Official ClickBench `hits` schema and Q0-Q42 query breakdown cross-referenced against SAGAX `master`.

Result: ClickBench directly exposes SAGAX's ~4 MiB `CountDistinct` settle ceiling, scalar `contains` loop in `text.rs`, and lack of dictionary/RLE/zone-map fast paths.

Evidence tier: 1 (official ClickBench repository and query suite).

Performance: Zero-data `offsets[i+1] != offsets[i]` skips >90% of rows on `SearchPhrase <> ''`; dictionary direct grouping avoids hashing low-cardinality strings; radix-partitioned `GroupTable`/`CountDistinct` avoids memory cliffs.

Correctness: Exact `COUNT(DISTINCT)` deduplication and exact `LIKE` semantics (case-sensitive and ASCII case-insensitive) must match `ReferenceEvaluator`.

Relevance: Drives ClickBench upgrades across Phases 1, 2, and 3.
