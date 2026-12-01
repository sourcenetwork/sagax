https://www.pdl.cmu.edu/PDL-FTP/Database/ngom-damon2021.pdf

Ngom, Menon, Butrovich, Ma, Lim, Mowry, Pavlo. "Filter Representation in Vectorized Query Execution". DaMoN 2021. Read from the PDF, 2026-12-01.

Load-bearing facts:
- Strategies: bitmap (BM) vs selection vector (SV) as filter representation; Full compute (all tuples, then mask) vs Selective/Partial (only selected tuples); Manual = hand-written AVX-512 kernel. Machine with AVX-512, NoisePage DBMS, Arrow storage.
- Sec 1 / Fig 1 (motivating filter): no strategy globally optimal. Selectivity 0 to 0.15: SVPartial and SVManual best. Above 0.15: hand-written SIMD kernel on bitmaps best, "up to 3-11x faster than the alternatives". Without custom SIMD, BMFull is best above 0.35 and "up to 2-7x faster".
- Sec 2: branching implementations only competitive when the branch is taken about 90% of the time or more (or 10% or less).
- Sec 3 (Fig 3, 4): for variable-length data and integer division (no data parallelism) SVPartial is optimal; Full is wasteful; SVPartial edges out BMPartial because of simpler iteration logic.
- Sec 3.4: recommended policy: Maps: Full above a per-primitive selectivity threshold, SVManual below. Updates (filters): BMFull above threshold, SVManual below. Threshold found by microbenchmark (Fig 8). Converting BM to SV has a small cost.
- Sec 4.2 (TPC-H Q6 SF10): mixed strategies beat non-mixed; BMFull+BMPartial and BMFull+SVManual are 1.3x faster than BMFull alone; scalar selective strategies BMPartial and SVPartial are 1.6x and 1.4x slower. Representation conversion costs 0.3% to 2%.
- Sec 3: "for the sake of simplicity" the authors recommend SVPartial as a default where thresholds are not tuned.
- Sec 5 (related work): SIMD effective on compute-heavy queries (Q6), ineffective on memory-access-heavy ones (Q4).

Critique / hidden assumptions:
- One machine with AVX-512; the thresholds are hardware specific (the authors prescribe measuring them). Full-compute gains depend on wide SIMD; on NEON (128-bit) or wasm simd128 the crossover moves and was not measured.
- Inputs are fixed-width numeric columns; document-store decoding is not covered.
