# SUMMARY-duckdb-2022-aggregate-hashtable

Claim: DuckDB beats generic hash aggregation by dispatching bounded dense integer keys to a direct-indexed `PerfectAggregateHashTable` and storing keys + packed accumulator states adjacent in spillable linear-probing row pages.

Method: DuckDB engineering documentation on aggregate hash tables and engine internals.

Result: Dense integer keys skip hashing and key comparison completely; general multi-column or high-cardinality keys use radix-partitioned spillable row pages with co-located accumulator bytes so `COUNT`/`SUM`/`AVG` share one cache-line update.

Evidence tier: 2 (engine author technical post & architecture docs).

Performance: Direct-index aggregation eliminates hash computation, probing loops, and closure callbacks; co-located accumulators cut passes from N aggregates to 1.

Correctness: Must fall back seamlessly to the hash table whenever a runtime key falls outside the bounded span.

Relevance: Directly informs SAGAX Phase 3's adaptive dense-key direct array + packed row-major accumulator states + `Sum`/`Avg` CSE.
