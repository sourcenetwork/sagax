# SUMMARY-khronos-2024-spirv-spec

Claim: Standard GPU compute formats (binary SPIR-V `Vec<u32>` with a 5-word header, plus text PTX, WGSL, and MSL) are simple enough to emit directly from SAGAX's typed SSA register IR in pure Rust with zero compiler or runtime dependencies.

Method: Khronos SPIR-V Unified Binary Specification review alongside WGSL/PTX/MSL emission structure.

Result: A valid SPIR-V module starts with a fixed 5-word header (`0x07230203`, version, generator, bound, schema=0) followed by 32-bit word-packed opcodes; PTX, WGSL, and MSL are structured text streams.

Evidence tier: 1 (Khronos official specification).

Performance: Emitting compute shaders directly in `Engine::run_job` avoids LLVM/MLIR/Tint/Shaderc dependencies, and caching emitted/driver-compiled blobs in `.sgax` eliminates compile latency on repeat runs.

Correctness: Straight-line compute kernels emitted from verified `ExprCode` preserve type safety and map cleanly to `CodeTag` + `GpuTargetTag` digest checks.

Relevance: Enables Phase 7 Tier 2 custom fused GPU kernels (`Filter -> Distance -> Partial TopK`) with zero new Cargo dependencies.
