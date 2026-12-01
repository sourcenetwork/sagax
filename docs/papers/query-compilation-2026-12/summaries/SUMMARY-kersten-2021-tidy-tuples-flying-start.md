Claim: A compact IR plus a direct x86 emitter (Flying Start) compiles faster than HyPer makes bytecode and runs close to LLVM code, removing the need for an interpreter tier.
Method: Umbra with Flying Start and LLVM back ends vs HyPer, DuckDB, MonetDB, PostgreSQL on TPC-H SF 0.01 (1 thread) and SF1 (20 threads); a 2000-join stress query.
Result: Table 2 (SF 0.01 geomean): Umbra total 1.24 ms vs HyPer bytecode 5.06, DuckDB 6.40, MonetDB 1.46, PostgreSQL 10.82. Table 3 (SF1): 108x faster compile than LLVM O3, 1.2x slower run time.
Evidence tier: 1
Performance: Native code at interpreter-level latency; LLVM kept only for long-running work.
Correctness: Read from the author manuscript. x86-64 only; one hand-written emitter per architecture.
Relevance: Medium. The argument for a fast native first tier instead of a bytecode tier; sagax cannot drop its interpreter (wasm32, iOS), so the lesson is that a native tier is worth it only if it compiles in about interpreter-preparation time.
