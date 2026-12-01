Claim: Copying pre-compiled stencils and patching holes compiles two orders of magnitude faster than LLVM -O0 and produces code 14% faster than -O0.
Method: Stencils built from C++ templates with Clang/LLVM at build time; evaluated on 8 TPC-H queries in a DSL (PochiVM) and on a Wasm compiler (PolyBenchC) vs Liftoff and LLVM.
Result: Fig. 24: up to 276x faster than -O0 to compile; code 22-25% slower than -O1 to -O3. Wasm: 4.9-6.5x faster compile than Liftoff, 39-63% faster code. Stencil library 98,831 stencils / 17.5 MB for the DSL.
Evidence tier: 1
Performance: Excellent compile latency; code quality near -O0 only when the source language is designed for stencils.
Correctness: Needs Clang and LLVM per target at build time; 8 queries, hand-coded plans; baseline interpreter is tuple-at-a-time. TPDE measured copy-and-patch on general IR at 2.38x slower code than -O0.
Relevance: Low-medium. Would add a build-time Clang dependency and a stencil set per target for sagax; the native targets already have Cranelift; the non-native targets (wasm32, iOS) cannot execute generated code anyway.
