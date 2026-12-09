https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html
https://nvidia.github.io/cccl/cub/ (NVIDIA CCCL / CUB deterministic execution notes)

Deterministic floating-point reduction, Dekker TwoSum compensated arithmetic, and associative error tracking on GPUs.

Load-bearing facts:
- Standard parallel floating-point tree reductions and `atomicAdd(float*, ...)` are non-deterministic because IEEE-754 addition is non-associative and threadblock/atomic scheduling order varies across runs.
- `atomicMin` / `atomicMax` on integers (including bit-ordered indices) ARE associative and commutative (`min(min(a,b),c) == min(a,min(b,c))`), making them bitwise deterministic regardless of warp scheduling.
- Dekker `TwoSum` (`s = a + b; v = s - a; t = (a - (s - v)) + (b - v)`) produces an exact primary+error pair `(s, t)` in pure `f32`, recovering ~53 bits of significand precision (double-single / ~f64 accuracy) on hardware that lacks native `f64` (WGSL, Apple MSL, or 1:64 FP64 GPUs).
- Bitwise reproducibility for floating-point sums requires either (a) fixed-order two-stage reduction (threadblocks write partial sums to fixed slots indexed by block ID, reduced in deterministic canonical order), (b) fixed-point integer conversion (associative, bounded range), or (c) explicit opt-in `CommutativeFast` mode when callers do not require bit-identical `SumF64` ordering.

Critique / relevance to SAGAX:
- SAGAX `SumF64` (`crates/sagax-simd/src/agg.rs:59-64`) specifies "Total in row order", and `benches/datafusion/src/checksum.rs` requires exact checksums with zero tolerance.
- Therefore Tier 2 GPU must implement:
  1. `atomicMin(&err_row, row_idx)` for exact least-row `Int64` overflow/div0/rem0 reporting matching CPU tiers.
  2. Explicit `FloatAggOrder` (`RowOrderExact`, `DeterministicTree`, `CommutativeFast`) so `Sum(Float64)`/`Avg(Float64)` never silently breaks exact row-order semantics.
  3. Deterministic `(key, row_ordinal)` tie-breaking in GPU radix sort and TopK.
  4. Dekker TwoSum `f32` or Top-(k * oversample) + CPU `f64` exact rerank for vector queries.
