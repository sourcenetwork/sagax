https://www.vldb.org/pvldb/vol11/p2209-kersten.pdf

Kersten, Leis, Kemper, Neumann, Pavlo, Boncz. "Everything You Always Wanted to Know About Compiled and Vectorized Queries But Were Afraid to Ask". PVLDB 11(13), 2018. Read from the PDF (pdftotext), 2026-12-01.

Setup (Sec 3.2-3.4): two engines in one C++ code base with identical algorithms and hash tables: Typer (data-centric compiled, HyPer style) and Tectorwise (TW, vectorized, VectorWise style). Intel i9-7900X Skylake X, GCC 7.2, TPC-H SF1 one thread unless noted. No overflow checking in either prototype.

Load-bearing facts:
- Fig 3 / Sec 4.1: single thread, neither dominates. Range: Typer faster by 74% (Q1) to TW faster by 32% (Q9). Quote: "the performance of both query processing paradigms is quite close".
- Table 1 (cycles per tuple, SF1, 1 thread): Q1 Typer 34 vs TW 59; Q6 11 vs 11; Q3 25 vs 24; Q9 74 vs 56; Q18 30 vs 48. TW executes up to 2.4x more instructions and up to 3.3x more L1 misses (Sec 4.1), caused by materializing primitive results into vectors.
- Sec 4.1 / Fig 4: TW's join advantage grows to up to 40% at larger scale factors, because simple probe loops keep more loads outstanding (memory stall counter).
- Sec 4.1: hash function choice is model dependent: Murmur2 suits TW, CRC-based hash improves Typer by up to 40% at large SF.
- Sec 4.2: interpretation overhead in TW is under 1.5% of runtime (SF10, profiled); L1 instruction cache misses negligible for both.
- Sec 4.3 / Fig 5: vector size below 64 or above 64K tuples hurts a lot; 1,000 is good for all queries; only Q3 is 15% faster at 64K.
- Table 2 (SF1, 1 thread, ms): HyPer / VectorWise / Typer / TW: Q1 53/71/44/85, Q6 10/21/15/15, Q3 48/50/47/44, Q9 124/154/126/111, Q18 224/159/90/154.
- Sec 5.1 / Fig 6: AVX-512 selection microbenchmark (L1 resident, dense): 8.4x over scalar branch-free; with an input selection vector (sparse) up to 2.7x; full TPC-H Q6 only 1.4x though ~90% of time is in SIMD primitives. Fig 7: on a 4 GB set, scalar and SIMD selection are nearly equal below 50% selectivity (memory bound).
- Footnote 6: with AVX2 a selection primitive needs a lookup table or BMI2 permutation logic (no compress store).
- Sec 5.2 / Fig 8: SIMD hashing 2.3x, gather 1.1x best case, SIMD probe primitive 1.4x; TPC-H join queries gain almost nothing (Fig 8d) because larger working sets are memory-latency bound (Fig 9).
- Sec 5.3 / Fig 10: of GCC 7.2, Clang 5.0, ICC 18 only ICC auto-vectorized a fair number of primitives (AVX-512 only); no significant runtime gain, some slowdowns.
- Sec 8.1: "For OLTP workloads, vectorization has little benefit over traditional Volcano-style iteration"; compilation suits stored procedures.
- Sec 8.4: adaptivity works best in an interpreter; VectorWise beats TW on Q1 by an adaptive per-vector switch from hash to ordered aggregation (exponential back-off when it fails).
- Sec 8.5: vectorized execution is at a disadvantage on composite sort keys (comparison decomposed into per-type primitives with a boolean vector between them).
- Sec 9.1: HyPer with Data Blocks is a hybrid: vectorized (precompiled) scans and decompression, compiled code for the rest, to avoid exponential code growth over attribute x compression-format combinations.

Critique / hidden assumptions:
- In-memory OLAP, columnar input already decoded; no decoding of row or document formats, no strings in the hot path of most measured queries.
- Single Intel microarchitecture for the main results (Sec 7 adds AMD Threadripper and Knights Landing; not read in detail here).
- Prototypes skip overflow checks; production systems pay for them (Sec 4.5).
