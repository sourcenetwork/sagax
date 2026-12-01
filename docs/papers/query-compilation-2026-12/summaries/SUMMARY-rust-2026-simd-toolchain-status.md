# SUMMARY rust-2026-simd-toolchain-status
Source: ../sources/rust-2026-simd-toolchain-status.md

- Claim: Stable Rust in 2026 has explicit intrinsics for x86 up to AVX-512, AArch64 NEON and wasm simd128, but not for SVE, RISC-V V or portable std::simd.
- Method: Release announcements, tracking issues, project goals.
- Result: AVX-512 stable since 1.89; NEON since 1.59; wasm simd128 since 1.54; SVE behind an unstable feature; std::simd unstable. Runtime detection check per call cost 51.1 vs 47.6 Mrays/s in a 2018 community test, removed by caching the result.
- Evidence tier: 2 (tier 3 for the dispatch cost)
- Performance: Dispatch must be hoisted to per kernel or per page.
- Correctness: target_feature functions called without the feature are undefined behaviour on x86/ARM; wasm validates modules instead.
- Relevance: SIMD kernels need one implementation per ISA family (SSE2/AVX2/AVX-512, NEON, simd128) plus scalar, with runtime selection on native and build-time selection on wasm. SVE and RVV get NEON or scalar until stable.
