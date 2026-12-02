//! Hand-written per-CPU-tier SIMD primitives shared by both the vectorized
//! interpreter and the Cranelift native tier.
//!
//! A single [`SimdTable`] of function pointers is resolved once when an
//! `Engine` is built (capped by `max_simd`). No CPU feature check occurs
//! per row or per chunk.

#[cfg(target_arch = "aarch64")]
pub mod aarch64;
pub mod scalar;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub mod wasm;
#[cfg(target_arch = "x86_64")]
pub mod x86;

use sagax_core::SimdTier;

/// Comparison operator tag passed to SIMD filter primitives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum CmpKind {
    /// `==`
    Eq = 0,
    /// `!=`
    Ne = 1,
    /// `<`
    Lt = 2,
    /// `<=`
    Le = 3,
    /// `>`
    Gt = 4,
    /// `>=`
    Ge = 5,
}

/// Function pointer table for vector arithmetic, comparisons, bitmap ops, aggregations,
/// and vector distance primitives.
#[derive(Clone, Copy, Debug)]
pub struct SimdTable {
    /// Active SIMD tier selected for this table.
    pub tier: SimdTier,
    /// Elementwise `out[i] = a[i].wrapping_add(b[i])` over `len` elements.
    pub add_i64: fn(&[i64], &[i64], &mut [i64]),
    /// Elementwise `out[i] = a[i].wrapping_sub(b[i])` over `len` elements.
    pub sub_i64: fn(&[i64], &[i64], &mut [i64]),
    /// Elementwise `out[i] = a[i].wrapping_mul(b[i])` over `len` elements.
    pub mul_i64: fn(&[i64], &[i64], &mut [i64]),
    /// Elementwise `out[i] = a[i] + b[i]` over `len` elements.
    pub add_f64: fn(&[f64], &[f64], &mut [f64]),
    /// Elementwise `out[i] = a[i] - b[i]` over `len` elements.
    pub sub_f64: fn(&[f64], &[f64], &mut [f64]),
    /// Elementwise `out[i] = a[i] * b[i]` over `len` elements.
    pub mul_f64: fn(&[f64], &[f64], &mut [f64]),
    /// Fused flat filter `vals[i] <op> param`, appending matching `u16` indices to `out_idx`.
    pub filter_i64_param: fn(&[i64], CmpKind, i64, &mut Vec<u16>),
    /// Fused flat filter `vals[i] <op> param`, appending matching `u16` indices to `out_idx`.
    pub filter_f64_param: fn(&[f64], CmpKind, f64, &mut Vec<u16>),
    /// Dense bitmap filter `vals[i] <op> param` writing 1 bit per row into `out_words`.
    pub filter_i64_param_bitmap: fn(&[i64], CmpKind, i64, &mut [u64]),
    /// Bitwise `dst[i] &= src[i]` over packed bitmap words.
    pub bitmap_and: fn(&mut [u64], &[u64]),
    /// Bitwise `dst[i] |= src[i]` over packed bitmap words.
    pub bitmap_or: fn(&mut [u64], &[u64]),
    /// Wrapping sum of `i64` slice.
    pub sum_i64: fn(&[i64]) -> i64,
    /// Minimum of non-empty `i64` slice.
    pub min_i64: fn(&[i64]) -> Option<i64>,
    /// Maximum of non-empty `i64` slice.
    pub max_i64: fn(&[i64]) -> Option<i64>,
    /// Sum of `f64` slice.
    pub sum_f64: fn(&[f64]) -> f64,
    /// `f32` inner product `sum(a[i] * b[i])`.
    pub dot_f32: fn(&[f32], &[f32]) -> f64,
    /// `f32` Euclidean distance `sqrt(sum((a[i] - b[i])^2))`.
    pub euclidean_f32: fn(&[f32], &[f32]) -> f64,
    /// `f32` cosine distance `1.0 - dot / (||a|| * ||b||)`.
    pub cosine_f32: fn(&[f32], &[f32]) -> f64,
}

impl SimdTable {
    /// Detect the best verified CPU tier up to `max_tier`.
    pub fn detect(max_tier: SimdTier) -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if max_tier >= SimdTier::Avx512
                && std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512dq")
                && std::arch::is_x86_feature_detected!("avx512vl")
            {
                return x86::avx512_table();
            }
            if max_tier >= SimdTier::Avx2 && std::arch::is_x86_feature_detected!("avx2") {
                return x86::avx2_table();
            }
            if max_tier >= SimdTier::Sse2 && std::arch::is_x86_feature_detected!("sse2") {
                return x86::sse2_table();
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if max_tier >= SimdTier::Neon {
                return aarch64::neon_table();
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            if max_tier >= SimdTier::Simd128 {
                return wasm::simd128_table();
            }
        }
        let _ = max_tier;
        Self::scalar()
    }

    /// Return the portable scalar [`SimdTable`].
    pub const fn scalar() -> Self {
        scalar::scalar_table()
    }

    /// Return the table for an explicit [`SimdTier`] if available on this machine, otherwise `None`.
    pub fn for_tier(tier: SimdTier) -> Option<Self> {
        match tier {
            SimdTier::Scalar => Some(Self::scalar()),
            #[cfg(target_arch = "x86_64")]
            SimdTier::Sse2 if std::arch::is_x86_feature_detected!("sse2") => {
                Some(x86::sse2_table())
            }
            #[cfg(target_arch = "x86_64")]
            SimdTier::Avx2 if std::arch::is_x86_feature_detected!("avx2") => {
                Some(x86::avx2_table())
            }
            #[cfg(target_arch = "x86_64")]
            SimdTier::Avx512
                if std::arch::is_x86_feature_detected!("avx512f")
                    && std::arch::is_x86_feature_detected!("avx512dq")
                    && std::arch::is_x86_feature_detected!("avx512vl") =>
            {
                Some(x86::avx512_table())
            }
            #[cfg(target_arch = "aarch64")]
            SimdTier::Neon => Some(aarch64::neon_table()),
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            SimdTier::Simd128 => Some(wasm::simd128_table()),
            _ => None,
        }
    }
}
