https://datafusion.apache.org/user-guide/configs.html
https://github.com/apache/datafusion/issues/17365

Apache DataFusion `perfect_hash_join` (`ArrayMap` inside `HashJoinExec`) and `DynamicFilterPhysicalExpr`.

Load-bearing facts:
- When a join has a single integer equijoin key (up to 64 bits, losslessly convertible to `u64`) and build-side row count `< u32::MAX`, DataFusion evaluates build-side `[min_key, max_key]` at runtime.
- Controlled by `datafusion.execution.perfect_hash_join_small_build_threshold` (default `1024`) and `datafusion.execution.perfect_hash_join_min_key_density` (default `0.15`, ratio `build_rows / (max_key - min_key + 1)`).
- When triggered, `HashJoinExec` replaces hash computation and probing with a direct-indexed contiguous array `map[key - min_key]`, giving O(1) lookup with zero hashing or bucket chaining.
- DataFusion also pushes build-side `DynamicFilterPhysicalExpr` (min/max bounds or membership) down into probe-side scans (`DataSourceExec`) with selectivity guardrails that back off if selectivity is poor.

Critique / relevance to SAGAX:
- In `benches/datafusion`, `customers.cust_id` is dense `0..N/100` (`density = 1.0`), so DataFusion's default `join` row runs `ArrayMap` (`0.34s` vs `0.86s` for its own hash-table mode at 20M rows, 1T).
- Restricting direct-array lookup only to unique inner joins misses outer/semi/anti or low-duplication joins that can store `(first_or_dup_tag)` per slot; SAGAX can support all `JoinKind`s in its direct-array path.
