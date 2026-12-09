# SUMMARY-ladner-2026-mlir-tpde

Claim: MLIR+LLVM incurs 50-150 ms query compilation latency and massive C++ toolchain weight; even with TPDE replacing LLVM, MLIR frontend overhead stays ~5 ms, whereas Cranelift + precompiled AOT primitives achieve ~100-500 us compiles with zero C++ dependencies.

Method: ADMS @ VLDB 2026 (LingoDB MLIR+TPDE), CGO 2024 (Engelke & Schwarz), and VLDB 2026 (FastCompose).

Result: LLVM compiles ~10x slower than Cranelift for ~12% faster scalar code; MLIR+LLVM hits 50-150 ms per SQL query; Cranelift lowers <=128-bit vectors; AOT composed primitives reach within 10% of full codegen.

Evidence tier: 1 (peer-reviewed / workshop papers + Cranelift docs).

Performance: Using precompiled `core::arch` SIMD primitives (AVX2+FMA, AVX-512, NEON) called via `NativeCtx` from Cranelift control-flow glue gives wide SIMD at 0 ns JIT warmup and sub-millisecond fusion compile cost.

Correctness: Rejecting MLIR preserves SAGAX's `Ledger` memory accounting, `wasm32` / minimal Rust builds, and zero-relocation PIC verification.

Relevance: Directly answers the MLIR question (Reject) and validates SAGAX Phase 6's hybrid compilation design.
