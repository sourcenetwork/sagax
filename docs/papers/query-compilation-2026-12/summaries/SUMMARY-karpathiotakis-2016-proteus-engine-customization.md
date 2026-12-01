# SUMMARY karpathiotakis-2016-proteus-engine-customization
Source: ../sources/karpathiotakis-2016-proteus-engine-customization.md

- Claim: Generating access code per data format and per query (including for JSON) removes most of the cost of querying raw, heterogeneous data.
- Method: Proteus engine (LLVM codegen) over CSV, JSON and binary inputs; structural index for JSON; comparison with MongoDB, PostgreSQL JSON and Spark on synthetic and real workloads.
- Result: 3-9x faster on a real workload. JSON structural index takes 21% of the JSON size and builds 4x faster than loading into MongoDB. When the schema is detected as fixed, the per-object field lookup is dropped.
- Evidence tier: 1
- Performance: Gains from specializing to the layout and touching only needed fields.
- Correctness: Fixed-schema fast path must detect and fall back on deviations.
- Relevance: Supports decode specialized by declared layout with a host fallback for rows that deviate, which the plan already has. For DFV self-describing parts, the analogue is caching the field-offset map per schema version and only re-parsing when the version differs.
