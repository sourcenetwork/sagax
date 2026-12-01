https://www.vldb.org/pvldb/vol15/p3372-pedreira.pdf

Pedreira et al. (Meta). "Velox: Meta's Unified Execution Engine". PVLDB 15(12), 2022. Read from the PDF, 2026-12-01.

Load-bearing facts:
- Sec 4.2 (vectors): StringView layout following Umbra: 16-byte value, "StringViews always store a small (4 bytes) prefix inline"; strings up to 12 bytes stored fully inline. Lazy vectors are loaded only on first use, so a column after a selective filter or join is decoded only for surviving rows. Encodings include flat, dictionary, constant, RLE, bias.
- Sec 4.3: expression evaluation passes down a row mask of active rows; null propagation by AND of null bitmaps with SIMD. Peeling: deterministic expressions over dictionary-encoded inputs evaluate over distinct values only. Adaptive conjunct reordering by score time / (1 + n_in - n_out), lowest first; AND/OR trees are flattened at compile time to maximize reordering.
- Sec 4.3.3: codegen is experimental: generates C++, invokes gcc/clang, links a shared library; "compilation times are usually high (up to 10s in some cases)"; targets long ETL queries and fixed expression trees.
- Sec 3.4.2: for the online feature-serving path (high QPS, small batches, "often a single record") the vectorized engine "is not the optimal fit due to the interpretation overhead".
- Sec 4.5.1: scans column by column; columns with filters first; adaptive filter order with the same score; SIMD filters process "roughly an integer hit per CPU clock using AVX2"; dictionary filter results cached.
- Sec 4.6: operators that implement a spill interface can be asked by a memory arbiter to spill; otherwise an allocation failure means continue without it or fail.
- Table 2 (3 TB TPC-H, 80 nodes): Prestissimo vs Presto Java wall time Q1 5 s vs 42 s (8.4x), Q6 1 vs 9 (9x), Q13 15 vs 31 (2x), Q19 6 vs 13 (2.1x). Sec 5: same production workload with 3x fewer servers.

Critique / hidden assumptions:
- Speedups are C++ vectorized vs Java, not vectorized vs compiled.
- The paper itself states the vectorized model is a poor fit for single-record, high-QPS requests, the access pattern of a document database's point queries.
