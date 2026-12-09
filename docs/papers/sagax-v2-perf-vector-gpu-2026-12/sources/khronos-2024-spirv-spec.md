https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html

Khronos SPIR-V Unified Specification (Binary Module Layout) and Direct GPU Target Formats (WGSL / PTX / MSL).

Load-bearing facts:
- A valid SPIR-V binary module is a flat `Vec<u32>` (little-endian 32-bit words) starting with a fixed 5-word header: Magic (`0x07230203`), Version (`0x00010300` for 1.3 or `0x00010600` for 1.6), Generator ID, ID Bound, and Schema (`0`).
- Every SPIR-V instruction is `(word_count << 16) | opcode` followed by 32-bit word operands; emitting straight-line compute kernels for relational filters, projections, `f32`/`f16`/`i8`/binary vector distances, and block TopK/reductions requires no external compiler library (LLVM, Tint, glslang, or Shaderc).
- Similarly, PTX (NVIDIA), WGSL (WebGPU), and MSL (Apple Metal) are structured text IRs that can be emitted directly from SAGAX's typed `ExprCode` / `StageOp` SSA-register bytecode (~500-1,000 LOC total in pure Rust, zero crate dependencies), compiled once per plan inside `Engine::run_job` by the host's `GpuExecutor` plug, and cached in `.sgax` segments under `CodeTag` + `GpuTargetTag`.

Critique / relevance to SAGAX:
- Proves zero-dependency custom GPU kernel generation is viable alongside precompiled host kernels, keeping `Cargo.toml` free of `wgpu`, `ash`, `cudarc`, `metal`, `llvm-sys`, or `mlir-sys`.
