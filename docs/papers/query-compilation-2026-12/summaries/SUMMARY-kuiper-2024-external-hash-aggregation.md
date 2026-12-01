# SUMMARY kuiper-2024-external-hash-aggregation
Source: ../sources/kuiper-2024-external-hash-aggregation.md

- Claim: Hash aggregation can degrade gracefully beyond memory if its data layout is spillable from the start.
- Method: DuckDB implementation with a page layout of fixed-size rows plus separate variable-size pages and explicit (page, offset) addressing; compared with HyPer, Umbra, ClickHouse on growing group counts under memory limits.
- Result: When data doubles past memory, HyPer slows by more than 10x, DuckDB and ClickHouse about 3x; Umbra aborts. Downside: with random high-cardinality keys, groups are re-added after each spill pass.
- Evidence tier: 1
- Performance: No cliff when crossing the memory limit; in-memory speed retained.
- Correctness: Pointers into pages must be recomputed (swizzled) after a page is reloaded.
- Relevance: Matches the plan's "operators that keep rows are charged to the host ledger and spilled through the host". Adopt the layout rules: fixed-size row part, variable data on separate pages, addresses as page ids plus offsets, so a page can go to the host and come back without a rewrite pass.
