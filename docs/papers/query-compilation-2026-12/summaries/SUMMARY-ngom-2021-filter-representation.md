# SUMMARY ngom-2021-filter-representation
Source: ../sources/ngom-2021-filter-representation.md

- Claim: Neither selection vectors nor bitmaps win everywhere; the choice depends on the primitive and the input selectivity.
- Method: Microbenchmarks of filter and map primitives under bitmap/selection-vector x full/selective x scalar/AVX-512 across selectivity 0..1, then TPC-H SF10 in NoisePage.
- Result: Selectivity below about 0.15: selection vector best. Above: AVX-512 bitmap kernel up to 3-11x faster; without hand SIMD, full-compute bitmap best above 0.35, up to 2-7x (Fig 1). Variable-length data and division: selective with selection vectors best (Fig 3, 4). TPC-H Q6: mixed strategy 1.3x over bitmap-full, scalar selective 1.4-1.6x slower; conversion BM->SV costs 0.3-2% (Sec 4.2).
- Evidence tier: 1
- Performance: Large gains only for data-parallel primitives on wide SIMD; small end to end.
- Correctness: Full computation evaluates inactive rows; must not trap or raise errors on them (division by zero, overflow) since those rows are logically absent.
- Relevance: The plan fixes "selection vector, rows not compacted". Evidence says that is the right default for decode, strings and divisions, but full computation over all lanes is faster for dense arithmetic and comparisons. Full computation is safe only because the plan already forbids trapping instructions; errors raised on inactive rows must be masked. Thresholds are hardware specific and were measured on AVX-512 only; NEON and simd128 thresholds are unknown.
