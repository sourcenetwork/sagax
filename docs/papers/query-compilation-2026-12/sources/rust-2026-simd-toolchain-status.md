https://blog.rust-lang.org/2025/08/07/Rust-1.89.0/
https://github.com/rust-lang/rust/pull/138940
https://blog.rust-lang.org/2022/02/24/Rust-1.59.0/
https://blog.rust-lang.org/2021/07/29/Rust-1.54.0/
https://github.com/rust-lang/rust/issues/86656
https://goals.rust-lang.org/2026/scalable-vectors.html (search summary only)
https://bitshifter.github.io/2018/06/20/the-last-10-percent

Rust SIMD toolchain status as of 2026-12, from release announcements, tracking issues and project goals (tier 2). Read 2026-12-01 unless marked.

Load-bearing facts:
- x86: AVX-512 target features and a large set of AVX-512 intrinsics stable since Rust 1.89 (2025-08-07; PR 138940 stabilized the target features). Many remain const-unstable. Phoronix reports AVX-512 FP16 intrinsics stable in 1.94 (2026-03; not opened).
- AArch64: Armv8.0 NEON intrinsics stable since 1.59 (2022-02-24 announcement).
- wasm32: simd128 intrinsics stable since 1.54 (2021-07-29); the announcement notes they need no target-feature safety requirement because WebAssembly validates code before running it. Inference (not stated in the source): there is no runtime feature detection inside wasm, so simd128 vs scalar is a build-time choice per module.
- SVE / SVE2: intrinsics behind the unstable stdarch_aarch64_sve feature; scalable vector types need a language change ("Sized hierarchy and scalable vectors", 2026 project goal, accepted, not stabilized). Search summary only.
- RISC-V V: no evidence found of stable vector intrinsics in std::arch.
- Portable SIMD (std::simd, tracking issue 86656): still unstable; stabilization PR unchecked; open questions include mask semantics. (Search summary; the tracking issue page was not opened.)
- Runtime dispatch cost (community, 2018, tier 3): a per-call is_x86_feature_detected! in a hot path cost 51.1 -> 47.6 Mrays/s against compile-time AVX2; caching the detection result once and branching on it restored full speed.

Implication: stable Rust gives hand intrinsics for x86 (SSE through AVX-512), NEON and wasm simd128, which covers the plan's shipped targets; SVE and RVV need scalar or NEON fallbacks for now; std::simd is not available on stable. Dispatch must be resolved once per kernel or per page, never per row.
