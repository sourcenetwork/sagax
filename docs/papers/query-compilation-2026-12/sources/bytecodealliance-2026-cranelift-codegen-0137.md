https://crates.io/crates/cranelift-codegen/0.137.2

Primary source: cranelift-codegen 0.137.2 and cranelift-codegen-meta 0.137.2 source, read from the local cargo registry on 2026-12-01. Also read: https://docs.wasmtime.dev/stability-tiers.html and https://github.com/bytecodealliance/wasmtime/blob/main/pulley/README.md (both fetched 2026-12-01).

Targets (src/isa/: aarch64, riscv64, s390x, x64, pulley32, pulley64; Cargo features x86, arm64, riscv64, s390x, pulley, host-arch default)
- Wasmtime stability tiers page: Cranelift is a Tier 1 compiler; Pulley is a Tier 2 "Execution Backend" ("More time fuzzing/baking"). Cranelift supports the simd proposal on x86_64, aarch64, s390x, riscv64 (needs the V extension, has_v) and Pulley.

SIMD widths
- IR types go up to 512 bits (types.rs tests name I8X64, F32X16; the CGO 2024 paper also says "vector types of up to 512 bits").
- Lowering: every vector shape matched in src/isa/x64/lower.isle is 128 bits: (multi_lane 32 4) x19, (16 8) x17, (64 2) x10, (8 16) x8; no 256- or 512-bit shape appears. isa/x64/lower/isle.rs:1344 tests `ty.is_vector() && ty.bits() <= 128`. aarch64 lower.isle matches 64- and 128-bit shapes only.
- Conclusion: on x86_64 the backend lowers vectors up to 128 bits (SSE/AVX-encoded 128-bit ops). Nothing wider than 128 bits is lowered on any backend read. A 256-bit AVX2 kernel cannot be expressed through Cranelift 0.137; it would have to be two 128-bit halves or a host helper.

Optimization levels and mid-end (cranelift-codegen-meta src/shared/settings.rs; src/context.rs)
- opt_level: `none` ("Minimise compile time by disabling most optimizations"), `speed`, `speed_and_size`.
- context.rs:194: the egraph pass runs only `if opt_level != OptLevel::None`.
- regalloc_algorithm: `backtracking` ("more expensive but generates better code") or `single_pass` ("quick compilation but ... more register spills and moves").
- enable_alias_analysis (redundant-load removal) only effective at speed levels. enable_verifier defaults to true ("makes compilation slower"): a production JIT should turn it off and test with it on.
- enable_probestack default false; is_pic default false; unwind_info and preserve_frame_pointers settings exist.

Relocations (src/isa/x64/inst/emit.rs, aarch64/inst/emit.rs)
- Relocation kinds emitted: x64 X86CallPCRel4, X86CallPLTRel4, X86PCRel4, X86GOTPCRel4, Abs8, TLS kinds; aarch64 Arm64Call, Abs8, TLS kinds. All arise from external names (calls, symbol addresses, TLS).
- Constants are placed in in-function islands by the MachBuffer (machinst/buffer.rs header) and resolved as label fixups, not relocations.
- So a function that calls helpers only through pointers loaded from a context argument, and references no global value or TLS, produces CompiledCode with no relocations. This matches the plan's rule; the plan's check of the relocation list is the right enforcement.

Compiled-code cache in Cranelift itself (src/incremental_cache.rs, feature `incremental-cache`, "experimental")
- Context::compile_with_cache with a CacheKvStore trait; key = hash of the function stencil, ISA name, triple, `isa.flags()`, `isa_flags_hash_key()`, and a version marker; "the key will be invalidated across different versions of cranelift".
- Implication: the key for native code includes all shared and ISA flags (opt level, regalloc algorithm, CPU features), not only the target and CPU features.

Pulley (README)
- "a portable bytecode and fast interpreter for use in Wasmtime"; portability first, speed second; not meant to be "the very fastest interpreter in the world"; "does not aim to support switching dynamically to JIT-compiled code"; "very much a work in progress". Cranelift is its main producer, using ISLE to form super-instructions.
- Stability page: Pulley lacks threads ("no known safe way to implement this").
- No published Pulley-vs-native or Pulley-vs-handwritten-interpreter number was found.

Not verified: Cranelift-vs-LLVM code quality beyond the CGO 2024 and TPDE measurements; any official compile-time numbers per release.
