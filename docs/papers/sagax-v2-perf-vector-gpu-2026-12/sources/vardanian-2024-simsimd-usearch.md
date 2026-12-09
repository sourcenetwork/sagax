https://github.com/ashvardanian/SimSIMD
https://ashvardanian.com/posts/simsimd-faster-scipy/

Vardanian. "SimSIMD" & "USearch" vector distance kernels across x86 AVX2/AVX-512, ARM NEON/SVE, f32/f16/i8/binary.

Load-bearing facts:
- Hand-written SIMD distance kernels (`Dot`, `L2^2`, `Cosine`, `Hamming`, `Jaccard`) with runtime CPU feature detection (`AVX-512F/FP16/VNNI/VPOPCNTDQ`, `AVX2+FMA`, `NEON`, `SVE`) achieve 3x to >200x speedups over unoptimized scalar/SciPy/BLAS loops, especially on quantized `f16`, `i8`, and binary (`popcnt`) vectors.
- Shrinking vectors from `f32` (32-bit) to `f16` (2x), `i8` (4x), or 1-bit binary (32x) directly removes the memory-bandwidth bottleneck during brute-force scans and graph traversal.
- Multiple independent SIMD accumulators hide FMA latency (4-way accumulation); keeping computations in native `f32` (or `i32` for `i8`, `u64` popcnt for binary) avoids `f32 -> f64` widening overhead inside the inner loop.

Critique / relevance to SAGAX:
- SAGAX's current `sagax-simd` vector kernels (`dot_f32_avx2`, `euclidean_f32_avx2`, `cosine_f32_avx2`, `dot_f32_avx512`, `dot_f32_neon`) widen every `f32` to `f64` inside the inner loop, do not detect or use `fma`, use only 1 accumulator in AVX-512, recompute `||query||` on every row in `cosine`, and are invoked 1 row at a time with `ScalarValue` boxing.
- Pure `core::arch` Rust intrinsics reproduce SimSIMD's exact kernel techniques with zero C or external crate dependencies.
