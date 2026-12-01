Claim: PostgreSQL's cost-based LLVM JIT should be off by default because its cost cannot be estimated and it causes performance cliffs.
Method: Commit message and community reports.
Result: Commit 7f8c88c2b872 (2026-04-02) turns jit off by default. One 2021 report: 44 ms without JIT vs 963 ms with JIT, of which 920 ms was JIT (optimization 508 ms, emission 348 ms).
Evidence tier: 2
Performance: Unbounded regressions when a planner estimate triggers an expensive compile.
Correctness: No JIT code cache; every execution compiles again.
Relevance: High as a negative example. sagax decides from measured interpreted time and measured compile cost and caches the code; both are what PostgreSQL lacks. Keep the decision measured, never estimated.
