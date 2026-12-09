# SUMMARY-vardanian-2024-simsimd-usearch

Claim: Hand-written SIMD kernels with native-width `f32`/`f16`/`i8`/binary accumulators and multiple independent accumulators achieve 3x to >200x speedups over unoptimized loops by hiding FMA latency and removing memory bandwidth bottlenecks.

Method: SimSIMD / USearch kernel architecture and benchmarks across AVX-512, AVX2+FMA, and ARM NEON/SVE.

Result: Native `f32` FMA, `f16` (2x memory shrink), `i8` (4x shrink), and 1-bit binary `popcnt` (32x shrink) keep distance computation memory-bandwidth bound without `f32 -> f64` per-lane widening overhead.

Evidence tier: 1 (open-source benchmarked library & author documentation).

Performance: Directly exposes why SAGAX's current widening `f32 -> f64` non-FMA per-row kernels underperform by an order of magnitude on vectors.

Correctness: Pure `core::arch` Rust intrinsics must be differentially tested against scalar `f64` reference within documented IEEE float tolerances (or periodic `f64` promotion every block for strict error bounds).

Relevance: Directly shapes SAGAX Phase 1 (`Buf<f32>`, `f16`/`i8`/`bits`) and Phase 6 batch FMA SIMD distance kernels.
