# SUMMARY qiao-2025-data-chunk-compaction
Source: ../sources/qiao-2025-data-chunk-compaction.md

- Claim: Filters and hash joins leave many near-empty chunks; compacting them adaptively speeds vectorized engines.
- Method: Measurement of chunk-reducing factors in DuckDB on JOB; compaction algorithms (binary, learned threshold, logical compaction for join probes) implemented in DuckDB.
- Result: 39% of chunks leaving hash joins on JOB hold one row (Fig 1). End to end +11.8% JOB, +6.1% TPC-DS, +4.6% TPC-H; up to 63% on join-heavy queries (Sec 1).
- Evidence tier: 1
- Performance: Moderate average, large for join-heavy queries with duplicate keys.
- Correctness: Compaction is a pure reordering of buffers; no semantic risk.
- Relevance: Directly contradicts an unconditional "rows are not compacted" rule. The plan should keep selection vectors for filters and add a compaction step (threshold chosen at run time) after joins and before expensive downstream kernels; Photon (1.5x on TPC-DS Q24) is independent confirmation.
