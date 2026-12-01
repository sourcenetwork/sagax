# SUMMARY kersten-2018-compiled-vs-vectorized
Source: ../sources/kersten-2018-compiled-vs-vectorized.md

- Claim: Data-centric compilation and vectorized interpretation are close in OLAP performance; compilation wins compute-bound pipelines that keep values in registers, vectorization wins memory-bound hash probes.
- Method: Two engines (Typer, Tectorwise) with identical algorithms and hash tables in one C++ code base; TPC-H subset and SSB; perf counters; Skylake X, AMD Threadripper, Knights Landing.
- Result: TPC-H SF1 one thread: Typer 74% faster on Q1, Tectorwise 32% faster on Q9 (Fig 3); cycles/tuple Q1 34 vs 59, Q9 74 vs 56 (Table 1). Interpretation overhead under 1.5% of runtime (Sec 4.2). Vector size 1K good for all, below 64 or above 64K bad (Fig 5). AVX-512 selection 8.4x in L1, 2.7x with input selection vector, 1.4x on Q6 (Fig 6); SIMD gains vanish for joins with large hash tables (Fig 8d, 9).
- Evidence tier: 1
- Performance: Up to 1.74x either way per query; SIMD helps only cache-resident, dense, compute-bound primitives.
- Correctness: Prototypes skip overflow checks; production systems pay for them (Sec 4.5).
- Relevance: Strongest single piece of evidence for the plan's tiering: a vectorized interpreter on every target loses little to a compiler on analytical pipelines, so wasm32/iOS are not second class for scans and joins. Cranelift pays off for arithmetic-heavy, cache-resident pipelines (Q1 type) and short OLTP-style requests (Sec 8.1). Vector size near 1K should be the default; the page bound must not force tiny vectors.
