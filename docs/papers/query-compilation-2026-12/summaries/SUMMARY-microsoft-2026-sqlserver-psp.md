Claim: A dispatcher plan that buckets runtime cardinality of up to three skewed predicates into low/medium/high selects among cached plan variants, fixing parameter sensitivity.
Method: Product documentation (SQL Server 2022, compatibility level 160).
Result: Up to 3 predicates, 3 buckets each, equality only; variant count capped (cap not published).
Evidence tier: 2
Performance: No numbers in the docs.
Correctness: Bounded variants prevent cache bloat; disabled with parameter sniffing.
Relevance: Medium. The design to adopt if one generic sagax plan proves value-sensitive: a bounded set of variants keyed by a selectivity bucket, still parameterized.
