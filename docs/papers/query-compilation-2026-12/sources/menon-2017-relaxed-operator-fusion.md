https://www.vldb.org/pvldb/vol11/p1-menon.pdf

Menon, Mowry, Pavlo. "Relaxed Operator Fusion for In-Memory Databases: Making Compilation, Vectorization, and Prefetching Work Together At Last". PVLDB 11(1), 2017. Read from the PDF, 2026-12-01.

Load-bearing facts:
- Abstract: ROF inserts staging points (small materialized vectors) into compiled pipelines so prefetching and SIMD can be applied; reduces OLAP query time by up to 2.2x and is up to 1.8x faster than other in-memory DBMSs. Peloton, LLVM 3.7 JIT, TPC-H SF10.
- Sec 5.2 Q1 case (Fig 10): ROF gives only 1.04x; SIMD predicate at 98% selectivity is offset by copying ids into the output vector; prefetching the 4-entry aggregate hash table makes the query slower. Quote: "Inaccurate statistics may lead the planner to incorrectly install an ROF stage boundary to enable prefetching resulting in reduced performance."
- Sec 5.2 Q3: SIMD predicates give marginal gains (1.02x on LineItem); prefetching hash buckets for joins whose tables exceed cache is the main gain (one step: 1.26x for the pipeline, 1.14x overall).
- Sec 5.4 / Fig 15: larger stage vectors help scan queries with low-selectivity predicates; no gain for joins beyond the memory-level-parallelism limit; Q3 stops improving above 16K tuples.
- Sec 5.5 / Fig 16: best group-prefetch size is 16 tuples on a CPU with 10 outstanding L1 misses per core; Q1 is fastest with no prefetching (hash table in L1).
- Sec 5.6 / Fig 17: with many threads ROF with prefetching improves 1.5 to 1.61x over baseline on join queries.
- Sec 5.7 / Fig 18 (single thread): Q1 HyPer 1.38x faster than Peloton-ROF (fixed-point vs float); Q3 ROF 1.8x vs Vector, 1.5x vs HyPer; Q6 5.4x vs Vector, 2.3x vs HyPer (HyPer version without SIMD); Q19 6x vs Vector, 8x vs HyPer, partly due to dictionary encoding.

Critique / hidden assumptions:
- The cross-system comparison mixes implementation differences (hash function, fixed-point arithmetic, dictionary encoding, LIKE implementation "that assumes clean input data", Sec 5.7). Only the within-Peloton ablations isolate ROF.
- Stage placement depends on statistics; the paper shows a wrong choice slows queries.
