Claim: Composing precompiled operators with LLVM-generated glue removes compilation cold starts, while full compilation continues in the background.
Method: Production Redshift; TPC-H/TPC-DS at 100 GB and 3 TB on serverless, plus fleet telemetry and a 363K-query dashboard workload.
Result: Table 5: cold queries 26.3x/39.1x slower than warm at 100 GB with plain compilation, 3.8x/3.3x with FastCompose (7-12x speedup). Table 6: compose median 91 ms vs g++ 2.4-5.5 s. Composed code within 10% of compiled.
Evidence tier: 1 (industry paper, production system)
Performance: Composition is a fast first native tier built from operators compiled ahead of time.
Correctness: Table 3: the code cache (hit rate above 99.9%) is still flushed by upgrades and missed on new shapes; constant parameterization fails when predicate count or order changes and removes some optimizations.
Relevance: Highest for the cache design. sagax's cache key includes the release, so every upgrade is a fleet-wide cold start, the failure Redshift names first. The interpreter tier is sagax's equivalent of composition.
