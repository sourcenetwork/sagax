# SUMMARY behm-2022-photon
Source: ../sources/behm-2022-photon.md

- Claim: A native vectorized interpreter is the better engineering choice for a production engine than code generation, with specialization added where it pays.
- Method: Internal prototypes of both models (Weld codegen vs vectorized C++); production engine evaluated on TPC-H/TPC-DS and customer workloads against the JVM code-generating Databricks Runtime.
- Result: TPC-H SF3000: up to 23x, average 4x vs DBR (Sec 6); adaptive join compaction 1.5x on TPC-DS Q24, and without it Photon regresses below the JVM codegen engine (Fig 9). Aggregation prototype took two months with codegen vs a couple of weeks vectorized (Sec 3.3, anecdotal).
- Evidence tier: 1 (industry paper; vectorized-vs-codegen part is anecdotal)
- Performance: Speedups confound native vs JVM; no clean vectorized-vs-compiled number.
- Correctness: Per-batch specialization (no NULLs, ASCII) is guarded by batch checks; fallback to the old engine for unsupported features.
- Relevance: Supports the interpreter-first plan and its per-operator observability. Two design inputs: (1) batch-level fast paths (no-null, ASCII) are cheap wins for the interpreter; (2) sparse batches after joins must be compacted or downstream interpretation overhead returns. Photon keeps hash tables row-wise, matching the plan's "rows kept across pages" copy.
