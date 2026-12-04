//! Hand-written per-CPU-tier SIMD primitives shared by both the vectorized
//! interpreter and the Cranelift native tier.
//!
//! A single [`SimdTable`] of function pointers is resolved once when an
//! `Engine` is built (capped via [`SimdTier::cap_for_arch`]). No CPU feature check
//! occurs per row or per chunk.

/// Call `$f::<KIND>($args..)` with the const generic fixed per arm, so the comparison kind is
/// decided once per call and every kernel body is straight-line for its kind.
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
macro_rules! dispatch_cmp {
    ($op:expr, $f:ident($($arg:expr),* $(,)?)) => {
        match $op {
            CmpKind::Eq => $f::<{ CmpKind::Eq as u8 }>($($arg),*),
            CmpKind::Ne => $f::<{ CmpKind::Ne as u8 }>($($arg),*),
            CmpKind::Lt => $f::<{ CmpKind::Lt as u8 }>($($arg),*),
            CmpKind::Le => $f::<{ CmpKind::Le as u8 }>($($arg),*),
            CmpKind::Gt => $f::<{ CmpKind::Gt as u8 }>($($arg),*),
            CmpKind::Ge => $f::<{ CmpKind::Ge as u8 }>($($arg),*),
        }
    };
}

#[cfg(target_arch = "aarch64")]
pub mod aarch64;
pub mod agg;
pub mod hash;
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(crate) mod hash_drive;
pub mod gate;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod lanes;
pub mod prim;
mod prim_call;
pub mod scalar;
mod cast;
pub mod mixed;
pub mod text;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub mod wasm;
#[cfg(target_arch = "x86_64")]
pub(crate) mod x86;

pub use prim::{
    ArithArgs, ArithKind, ArithOut, CmpArgs, MAX_ROWS, NumArg, OUT_BITS, OUT_BOOL, OUT_IDX,
    OutArg, PRIM_BAD, PRIM_ERR, PRIM_OK, PrimTable, RawErr, SEL_ALL, SEL_BITS, SEL_IDX, SelArg,
    decode_kind, encode_kind, error_message,
};
pub use prim_call::into_error;
use sagax_core::{Result, SimdTier};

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

impl CmpKind {
    /// The kind whose discriminant is `k` (a compile error in a const context otherwise), for kernels monomorphised per kind (see `dispatch_cmp`).
    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    #[inline(always)]
    pub(crate) const fn from_u8(k: u8) -> Self {
        match k {
            0 => Self::Eq,
            1 => Self::Ne,
            2 => Self::Lt,
            3 => Self::Le,
            4 => Self::Gt,
            5 => Self::Ge,
            _ => panic!("not a CmpKind discriminant"),
        }
    }
}

/// Checked integer binary vector primitive function pointer type.
pub type CheckedBinOpI64 = fn(&[i64], &[i64], &mut [i64]) -> Result<()>;

/// Function pointer table for vector arithmetic, checked ops, comparisons, bitmap ops,
/// aggregates, and vector distance primitives.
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
    /// Elementwise checked `a[i] + b[i]` returning overflow error.
    pub checked_add_i64: CheckedBinOpI64,
    /// Elementwise checked `a[i] - b[i]` returning overflow error.
    pub checked_sub_i64: CheckedBinOpI64,
    /// Elementwise checked `a[i] * b[i]` returning overflow error.
    pub checked_mul_i64: CheckedBinOpI64,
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
    /// Dense bitmap filter `vals[i] <op> param` writing 1 bit per row into `out_words`.
    pub filter_f64_param_bitmap: fn(&[f64], CmpKind, f64, &mut [u64]),
    /// Two-column filter `a[i] <op> b[i]`, appending matching `u16` indices to `out_idx`.
    pub filter_i64_col: fn(&[i64], CmpKind, &[i64], &mut Vec<u16>),
    /// Two-column filter `a[i] <op> b[i]`, appending matching `u16` indices to `out_idx`.
    pub filter_f64_col: fn(&[f64], CmpKind, &[f64], &mut Vec<u16>),
    /// Selection-aware `i64` filter testing only active `selection` rows.
    pub filter_i64_selected: fn(&[i64], &[u16], CmpKind, i64, &mut Vec<u16>),
    /// Selection-aware `f64` filter testing only active `selection` rows.
    pub filter_f64_selected: fn(&[f64], &[u16], CmpKind, f64, &mut Vec<u16>),
    /// Bitwise `dst[i] &= src[i]` over packed bitmap words.
    pub bitmap_and: fn(&mut [u64], &[u64]),
    /// Bitwise `dst[i] |= src[i]` over packed bitmap words.
    pub bitmap_or: fn(&mut [u64], &[u64]),
    /// `f32` inner product `sum(a[i] * b[i])`.
    pub dot_f32: fn(&[f32], &[f32]) -> f64,
    /// `f32` Euclidean distance `sqrt(sum((a[i] - b[i])^2))`.
    pub euclidean_f32: fn(&[f32], &[f32]) -> f64,
    /// `f32` cosine distance `1.0 - dot / (||a|| * ||b||)`.
    pub cosine_f32: fn(&[f32], &[f32]) -> f64,
    /// Key hash of an `i64` column: `h[i] = hash_word(h[i], v[i])` for each selected row, a NULL
    /// row mixing `NULL_WORD`.
    pub hash_i64: hash::HashFixed<i64>,
    /// Key hash of a `f64` column: an exact `i64` hashes as that integer, `-0.0` as 0, every NaN
    /// as one NaN, so values `total_cmp` equal to an `i64` hash equal to it.
    pub hash_f64: hash::HashFixed<f64>,
    /// Key hash of a timestamp column (its `i64`).
    pub hash_ts: hash::HashFixed<i64>,
    /// Key hash of a Bool column (0 or 1 per byte).
    pub hash_bool: hash::HashFixed<u8>,
    /// Key hash of a string or bytes view column, the nano form over the value's bytes at every
    /// length. Unsafe: the pointer of every selected valid view longer than 12 bytes must be valid.
    pub hash_view: hash::HashView,
    /// The aggregate primitives (Count, Sum, Avg, Min, Max; grouped and reduction forms).
    pub agg: agg::AggPrims,
    /// The selection-aware primitives of this tier, as C-ABI entries (see [`prim`]). Call them
    /// through the safe methods `cmp_i64`, `cmp_f64`, `arith_i64`, `arith_f64`, `mask_to_idx` and
    /// `validity_and`.
    pub prims: PrimTable,
}

impl SimdTable {
    /// Detect the best verified CPU tier capped cleanly by `max_tier` for the current architecture.
    pub fn detect(max_tier: SimdTier) -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            let hw = if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512dq")
                && std::arch::is_x86_feature_detected!("avx512vl")
            {
                SimdTier::Avx512
            } else if std::arch::is_x86_feature_detected!("avx2") {
                SimdTier::Avx2
            } else if std::arch::is_x86_feature_detected!("sse2") {
                SimdTier::Sse2
            } else {
                SimdTier::Scalar
            };
            match SimdTier::cap_for_arch(hw, max_tier) {
                SimdTier::Avx512 => x86::avx512_table(),
                SimdTier::Avx2 => x86::avx2_table(),
                SimdTier::Sse2 => x86::sse2_table(),
                _ => Self::scalar(),
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if SimdTier::cap_for_arch(SimdTier::Neon, max_tier) == SimdTier::Neon {
                return aarch64::neon_table();
            }
            Self::scalar()
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            if SimdTier::cap_for_arch(SimdTier::Simd128, max_tier) == SimdTier::Simd128 {
                return wasm::simd128_table();
            }
            Self::scalar()
        }
        #[cfg(not(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        {
            let _ = max_tier;
            Self::scalar()
        }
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
