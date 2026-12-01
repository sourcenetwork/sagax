Claim: An in-memory LRU cache of compiled fragments keyed by serialized IR cuts latency for short queries.
Method: Impala on TPC-DS 1 TB, 10 executors.
Result: Geomean -4.8%; -22% for queries under 2 s.
Evidence tier: 2
Performance: Modest overall gain because the IR is still built on a hit and literals defeat reuse.
Correctness: Scan fragments differing only in a literal miss; native-UDF fragments are not cached.
Relevance: Medium. Negative example that supports sagax's choice: key on value-free plan bytes, not on literal-bearing IR.
