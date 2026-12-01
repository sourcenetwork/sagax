Claim: Cranelift's aegraph mid-end costs about 7-8% more compile time than the classical pipeline and gives about 2% better code.
Method: Maintainer blog post with Sightglass measurements on Wasm benchmarks.
Result: About 7-8% compile time, about 2% run time; full union nodes vs eager pick about 0.1% (noise).
Evidence tier: 2
Performance: The optimizing mid-end is a small lever on Wasm workloads.
Correctness: Not discussed beyond rewrite-rule soundness.
Relevance: Medium. Suggests `opt_level=none` loses little for IR that sagax already simplifies; the larger compile-time lever is the register allocator (single_pass vs backtracking). Must be measured on sagax kernels.
