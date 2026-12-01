Claim: Interpreting a query while it compiles in the background, with parameterized plans persisted on disk, hides compile latency.
Method: Product documentation.
Result: interpret_first default since 6.8; example first run 0.02 s interpreted vs 0.13 s compiled. In-memory plans expire after 720 minutes; on-disk plans persist; ANALYZE invalidates both.
Evidence tier: 2
Performance: Example timings only.
Correctness: Some function arguments are not parameterized because they change the code (ROUND decimals, DATE_FORMAT format, EXTRACT unit).
Relevance: High. The closest commercial match to sagax (parameterized shapes, interpret first, persistent plan cache). Its non-parameterized argument list tells sagax which literals must stay constants.
