https://learn.microsoft.com/en-us/sql/relational-databases/performance/parameter-sensitive-plan-optimization

Microsoft Learn, "Parameter Sensitive Plan optimization" (SQL Server 2022 and later, compatibility level 160). Fetched 2026-12-01.

- Problem: one cached plan for a parameterized query is optimal for some values and bad for others (parameter sensitivity, "parameter sniffing").
- Mechanism: at initial compile, statistics histograms find up to three out-of-model predicates with skewed distributions; the optimizer builds a dispatcher plan. At run time the dispatcher buckets each predicate's cardinality into three ranges (low, medium, high) and selects a query variant; each variant is compiled and cached separately.
- Scope: equality predicates only.
- The number of variants per dispatcher is capped; the cap is not documented, stated as a guard against plan-cache bloat.
- Disabled when parameter sniffing is disabled (for example by the PARAMETER_SNIFFING database-scoped configuration).
- Oracle analogue (blogs only, no official doc read): adaptive cursor sharing marks a cursor bind-sensitive, becomes bind-aware after a bad execution, and matches child cursors by selectivity ranges.

Relevance: the established design for one parameterized statement with value-dependent plans is a small, bounded set of variants keyed by a coarse selectivity bucket, chosen at run time. For sagax the bucket would join the cache key; the per-plan record already measures what a bucket choice needs.
