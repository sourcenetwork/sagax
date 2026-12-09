# SUMMARY-gao-2023-adsampling

Claim: Progressive distance testing against a live TopK threshold cuts effective distance dimension cost from O(d) to O(log d) in ADSampling, while progressive `L2^2` prefix testing yields exact deterministic early-abort with zero recall loss.

Method: ACM SIGMOD 2023 paper on Distance Comparison Operations (DCOs) in high-dimensional TopK and ANN search.

Result: Virtually zero recall loss in randomized ADSampling across high-dimensional benchmarks; deterministic `L2^2` early-abort guarantees exact equivalence to full `L2` TopK because squared element terms are non-negative.

Evidence tier: 1 (peer-reviewed ACM SIGMOD 2023 paper).

Performance: Avoids scanning remaining vector dimensions once partial `L2^2` sum exceeds the `k`-th heap threshold (`TopKGate`), and eliminates `sqrt()` on every rejected row.

Correctness: Exact `L2^2` early-abort is 100% mathematically equivalent to full `L2` TopK (provable in Lean 4); randomized ADSampling requires an approximate-mode opt-in.

Relevance: Guides SAGAX Phase 6's fused `Distance + TopKGate` early-abort kernel.
