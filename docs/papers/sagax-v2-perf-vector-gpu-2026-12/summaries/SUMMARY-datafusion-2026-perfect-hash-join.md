# SUMMARY-datafusion-2026-perfect-hash-join

Claim: DataFusion's `HashJoinExec` wins 1:N dense integer joins via an adaptive `ArrayMap` direct-lookup array and build-side `DynamicFilterPhysicalExpr` pushdown.

Method: Official DataFusion configuration docs and `perfect_hash_join` design/issue tracking (#17365).

Result: Triggers when single integer key <= 64 bits, build rows < `u32::MAX`, and key range < `1024` or density >= `0.15`, bypassing hashing and collision probing with O(1) array indexing (`key - min`). Dynamic filters push build bounds to probe scans.

Evidence tier: 1 (official docs / repo issue).

Performance: Eliminates hash computation and bucket chasing (`0.34s` default vs `0.86s` hash-table mode in SAGAX's own 20M `benches/datafusion` run).

Correctness: Requires single integer key range check; SAGAX can generalize direct-array lookup beyond unique inner joins by encoding duplicate overflow tags per slot.

Relevance: Directly explains DataFusion's `join` lead on `customers JOIN orders` and defines SAGAX Phase 4's adaptive direct-array + Bloom pushdown path.
