# SUMMARY-sagax-master-code-audit

Claim: Every `benches/datafusion` gap and every vector/GPU limitation in SAGAX `master` (`18b3278`) traces directly to concrete per-row copies, indirections, disabled gates, and missing primitives.

Method: Direct `file:line` audit of `crates/` and `benches/datafusion/` alongside recorded 20M-row 1-thread measurements (`docs/decs/performance-conformance_DECS.md:140`).

Result: `topk` (`0.020-0.023s` vs `0.026-0.030s`), `req_one` (`1.44-1.60 us` vs `4.53-4.85 us`), and `req_topk` (`47-50 us` vs `104-109 us`) already beat DataFusion; `filter`, `req_point`, `req_filter`, `groupby`, `join`, and `sort` lose due to eager `StringView` building, `KeptStore::cell` closure chasing, redundant `Sum`/`Avg` passes, legacy row-allocating `ExternalSort`, and empty `gate.rs` tables. `FixedVector` and `Distance` copy query and column vectors per chunk and run widening non-FMA loops per row.

Evidence tier: 1 (source code and measured repo benchmark logs).

Performance: Fixing `FixedVector` `Vec -> Buf` and `Distance` param broadcast eliminates ~12 MiB/chunk of copies at 1536-dim; replacing legacy `ExternalSort` and adding dense/inline hash fast paths removes the 5x-15x gaps.

Correctness: Exact `file:line` pointers verified against `18b3278`.

Relevance: Baseline ground truth for every phase of the plan.
