Claim: A TPDE back end for MLIR cuts machine-code generation by up to 66x and lets an MLIR engine beat HyPer and DuckDB end to end at SF1.
Method: LingoDB with LLVM and TPDE back ends, TPC-H and TPC-DS, x86-64 and ARM; compared with HyPer, Umbra, DuckDB.
Result: Abstract: MLIR engines take 50-150 ms to compile typical queries; TPDE generates code up to 66x faster. Sec. 5: 16-19x faster than LLVM O0, execution between LLVM O0 and LLVM Opt.
Evidence tier: 1 (workshop paper)
Performance: Compile latency moves below the vectorized engine's total at SF1.
Correctness: Not assessed; per-query tables not extracted.
Relevance: Low-medium. Shows the 2026 TUM/CedarDB direction is a single-pass back end plus LLVM, not Cranelift.
