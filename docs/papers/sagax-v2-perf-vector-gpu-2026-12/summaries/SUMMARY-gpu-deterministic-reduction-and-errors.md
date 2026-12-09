# SUMMARY-gpu-deterministic-reduction-and-errors

Claim: Bitwise-exact GPU equivalence with CPU tiers requires `atomicMin` least-row error tracking, deterministic `(key, row_ordinal)` tie-breaking, explicit `FloatAggOrder` policies for non-associative `f64` sums, and Dekker TwoSum or exact CPU reranking for vector distances.

Method: Review of CUDA/CCCL deterministic execution rules, IEEE-754 non-associativity, and Dekker `TwoSum` compensated arithmetic.

Result: `atomicMin` is associative/deterministic for finding the exact lowest failing row; unordered `atomicAdd` / unsequenced reductions violate `SumF64`'s row-order contract; fixed-block-slot reductions are deterministic; Dekker `TwoSum` recovers ~53-bit precision using pure `f32`.

Evidence tier: 1 (vendor programming guides & numerical analysis algorithms).

Performance: Fixed-slot 2-stage reduction and `atomicMin` keep full GPU parallelism while preserving exactness.

Correctness: Guarantees `Reference == Tier 0 == Tier 1 == Tier 2` across errors, TopK/Sort ties, and aggregate semantics.

Relevance: Core correctness foundation for SAGAX Tier 2 GPU execution.
