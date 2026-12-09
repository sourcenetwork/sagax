# SUMMARY-sirius-2025-gpu-sql

Claim: Placing a GPU execution layer behind a clean plan/IR boundary with automatic CPU fallback yields 3.25x-7x TPC-H speedups and up to 7.4x-8.3x cost efficiency, while heavy C++/CUDA library dependencies (`libcudf`) severely restrict portability.

Method: Sirius (UW-Madison & NVIDIA) DuckDB/Substrait GPU extension benchmarks on TPC-H (up to SF100/10 TB) and ClickBench.

Result: Strong speedups when data stays GPU-resident, but `libcudf` restricts Sirius to Linux x86_64/arm64, breaks minimal/embedded targets, and adds CPU<->GPU round-trip penalties on partial coverage.

Evidence tier: 1 (system paper + official extension documentation).

Performance: Validates plan-boundary GPU offload with CPU fallback when GPU coverage or batch size warrants it.

Correctness: Replacing Sirius's bundled `libcudf` dependency with a host-implemented `GpuExecutor` plug trait in `sagax-core` preserves zero external crate dependencies and full platform portability.

Relevance: Direct architectural blueprint for Phase 7's `GpuExecutor` plug boundary.
