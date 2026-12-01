Claim: A single-pass back-end framework adaptable to any SSA IR compiles 10-20x faster than LLVM -O0 with similar code, and beats copy-and-patch on code quality.
Method: TPDE back ends for LLVM IR (SPECint 2017), Cranelift IR inside Wasmtime (Sightglass, PolyBench) and Umbra IR (TPC-DS SF1), on x86-64 and AArch64.
Result: Sec. 5.2.2: geomean 12.15x (x86-64) and 18.96x (AArch64) faster than LLVM -O0, run time within +-9%. Copy-and-patch code is 2.38x slower than LLVM -O0. Fig. 9: 4.27x faster than Cranelift and 2.68x faster than Cranelift with single_pass, code 1.64x slower than backtracking Cranelift. Fig. 10: Umbra TPC-DS SF1 compile 0.087 s vs DirectEmit 0.11 s vs LLVM-O0 2.504 s at equal run time.
Evidence tier: 1
Performance: Matches a hand-written direct emitter with a third of the code (3.6k vs 11k lines). No vector support in the CLIF back end.
Correctness: Relies on LLVM-generated snippet encoders; C++ only; ELF x86-64 and AArch64 only; the Umbra back end hard-codes symbol addresses.
Relevance: High as a benchmark of what is possible: Cranelift's own fast path (single_pass) is still 2.7x slower to compile than a true single-pass design. Not adoptable directly (C++, no SIMD, no Rust API found).
