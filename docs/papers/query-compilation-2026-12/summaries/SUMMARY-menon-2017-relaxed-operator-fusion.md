# SUMMARY menon-2017-relaxed-operator-fusion
Source: ../sources/menon-2017-relaxed-operator-fusion.md

- Claim: Compiled pipelines gain by inserting small materialization stages where prefetching or SIMD can work across tuples.
- Method: Peloton with LLVM; staged pipelines with ablations per optimization on TPC-H SF10; single and multi-threaded; comparison with Vector and HyPer.
- Result: Up to 2.2x over its own fused baseline, up to 1.8x over other systems (abstract). Prefetching buckets of out-of-cache join tables is the main gain (Q3 step 1.14x overall); SIMD predicates at 98% selectivity give 1.04x; prefetching an L1-resident table slows Q1 (Fig 10, 16). Best group prefetch size 16 tuples (Fig 16). Multi-thread joins 1.5-1.61x (Fig 17).
- Evidence tier: 1
- Performance: Gains concentrated in joins whose tables exceed cache; wrong stage placement makes queries slower.
- Correctness: No correctness issue; the risk is statistics-driven stage placement.
- Relevance: The plan's Cranelift tier lowers the same bytecode as the vector interpreter, so it is naturally "relaxed fusion": vector boundaries exist where the bytecode has them. Design implication: keep vector boundaries before hash probes in compiled code too (do not fuse a probe into a scan loop), and make prefetching a runtime decision based on table size, not a plan constant.
