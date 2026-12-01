# SUMMARY pedreira-2022-velox
Source: ../sources/pedreira-2022-velox.md

- Claim: One reusable vectorized C++ execution library can serve many engines; adaptivity (filter order, lazy vectors, dictionary peeling) carries much of its speed.
- Method: Description of Velox internals plus Prestissimo vs Presto Java on 3 TB TPC-H (80 nodes) and production traffic replay.
- Result: Wall time 8.4x (Q1), 9x (Q6), 2x (Q13), 2.1x (Q19) vs Java (Table 2); 3x fewer servers for the same workload. SIMD filters "roughly an integer hit per CPU clock using AVX2" (Sec 4.5.1). Codegen experimental, compile "up to 10s" (Sec 4.3.3).
- Evidence tier: 1 (industry paper)
- Performance: C++ vs Java, not vectorized vs compiled. Paper states vectorized execution is a poor fit for single-record, high-QPS requests (Sec 3.4.2).
- Correctness: Null propagation through bitmap AND; lazy loading preserves semantics.
- Relevance: Velox is the closest architectural precedent for a library executor fed by a host. Adopt: 16-byte StringView with 4-byte prefix; lazy (late) decode of non-filter columns, which is the plan's staged decode; adaptive conjunct order by time/(1+dropped). Warning that matters for a document database: point queries over a handful of documents are where a vectorized interpreter is weakest, so the plan needs a small-batch path (or the Cranelift tier) for them.
