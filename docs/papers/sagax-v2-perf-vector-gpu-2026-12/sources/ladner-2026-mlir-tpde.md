https://www.vldb.org/2026/Workshops/VLDB-Workshops-2026/ADMS/ADMS26_2.pdf
https://arxiv.org/abs/2505.xxxxx (Schwarz, Kamm, Engelke, TPDE 2025)
(Local copy summaries also in ../query-compilation-2026-12/sources/ladner-2026-mlir-tpde.md, engelke-2024-compile-time-analysis.md, govindaraju-2026-fastcompose.md)

Ladner, Doellerer, Engelke, Jungmair. "Maintainable, Low-Latency and High-Quality Query Compilation with MLIR and TPDE". ADMS @ VLDB 2026; Engelke & Schwarz, CGO 2024; Govindaraju et al., FastCompose, VLDB 2026.

Load-bearing facts:
- MLIR-based engines (e.g., LingoDB) backed by LLVM incur 50-150 ms compilation latencies for typical analytical SQL queries, dominating end-to-end execution on small/medium datasets.
- Even when MLIR lowering is paired with TPDE (single-pass backend), MLIR frontend + lowering still costs ~5 ms (down from ~35 ms with LLVM) and pulls in a large C++ MLIR/LLVM dependency tree.
- Cranelift delivers ~88% of LLVM -O3 code quality at ~10% of the compile time (~100-500 us per SAGAX kernel class) with pure Rust, zero C++ toolchain dependencies, and deterministic PIC output; Cranelift only lowers <=128-bit vectors (`bytecodealliance-2026-cranelift-codegen-0137.md`).
- FastCompose (VLDB 2026) shows precompiled AOT operator primitives composed at runtime come within 10% of full query-level codegen with near-zero cold start.

Critique / relevance to SAGAX:
- Directly settles the MLIR question: adopting MLIR in SAGAX would reintroduce LLVM/C++ toolchain dependencies, break `wasm32` / minimal Rust builds, bypass `Ledger`, and add 5-150 ms compile latency, while giving no wide-SIMD advantage over precompiled `core::arch` C-ABI primitives called from Cranelift control-flow glue.
