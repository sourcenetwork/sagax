//! The gate that decides which body serves each primitive on each CPU tier.
//!
//! One rule for every primitive: a SIMD body is on only where the per-primitive microbench
//! (`benches/benches/primitives.rs`) measures it faster than the scalar body outside the spread,
//! under both builds; elsewhere the entry keeps the scalar body, which is always there. A bitmap
//! crossover is entered only where measured. An entry is added with the bench line and the
//! decisions row that justify it, and the table below starts empty: nothing is measured yet, so
//! every primitive runs its scalar body and no crossover is entered.

use sagax_core::SimdTier;

/// The tiers a CI machine runs against the scalar tier on every pull request: SSE2 and AVX2 on
/// Linux x86_64, NEON on Linux aarch64 and macOS arm64 (`.github/workflows/pbt.yml`). A tier
/// outside this list is never switched on, whatever its measurement says; AVX-512 stays out until
/// a CI machine that always has it runs it, and `simd128` until a browser job does.
pub const CI_TESTED: &[SimdTier] = &[SimdTier::Sse2, SimdTier::Avx2, SimdTier::Neon];

/// Whether `tier` is in [`CI_TESTED`].
pub fn ci_tested(tier: SimdTier) -> bool {
    CI_TESTED.contains(&tier)
}

/// Whether `tier` can exist on the target this binary was built for.
pub const fn on_this_target(tier: SimdTier) -> bool {
    match tier {
        SimdTier::Scalar => true,
        SimdTier::Sse2 | SimdTier::Avx2 | SimdTier::Avx512 => cfg!(target_arch = "x86_64"),
        SimdTier::Neon => cfg!(target_arch = "aarch64"),
        SimdTier::Simd128 => cfg!(all(target_arch = "wasm32", target_feature = "simd128")),
    }
}

/// A primitive of the table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Prim {
    /// `cmp_i64` (Int64 and Timestamp).
    CmpI64,
    /// `cmp_f64`.
    CmpF64,
    /// `arith_i64`.
    ArithI64,
    /// `arith_f64`.
    ArithF64,
    /// `mask_to_idx`.
    MaskToIdx,
    /// `validity_and`.
    ValidityAnd,
}

/// What the gate says about one primitive on one tier.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GateEntry {
    /// The tier measured.
    pub tier: SimdTier,
    /// The primitive measured.
    pub prim: Prim,
    /// The tier's SIMD body beats the scalar body outside the spread.
    pub simd_on: bool,
    /// The share of the chunk entering the part at or above which the block (bits) body wins;
    /// `None`: no crossover measured, the part always runs indexed.
    pub bitmap_crossover: Option<f64>,
    /// The bench line that measured it.
    pub bench: &'static str,
    /// The decisions row with machine, commit and numbers.
    pub decision: &'static str,
}

/// Every measured entry. Empty: nothing is measured yet.
pub const ENTRIES: &[GateEntry] = &[];

/// The entry for `prim` on `tier`, if one was measured.
pub fn entry(tier: SimdTier, prim: Prim) -> Option<&'static GateEntry> {
    ENTRIES.iter().find(|e| e.tier == tier && e.prim == prim)
}

/// Whether the SIMD body of `prim` is on for `tier`: false unless a measured entry says so.
pub fn simd_body_on(tier: SimdTier, prim: Prim) -> bool {
    entry(tier, prim).is_some_and(|e| e.simd_on)
}

/// The measured bitmap crossover of `prim` on `tier`, `None` when none was entered.
pub fn bitmap_crossover(tier: SimdTier, prim: Prim) -> Option<f64> {
    entry(tier, prim).and_then(|e| e.bitmap_crossover)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ci_tested_is_sse2_avx2_and_neon() {
        assert!(ci_tested(SimdTier::Sse2) && ci_tested(SimdTier::Avx2) && ci_tested(SimdTier::Neon));
        assert!(!ci_tested(SimdTier::Avx512) && !ci_tested(SimdTier::Simd128));
        assert!(on_this_target(SimdTier::Scalar));
    }

    #[test]
    fn nothing_is_on_before_it_is_measured() {
        for prim in [
            Prim::CmpI64,
            Prim::CmpF64,
            Prim::ArithI64,
            Prim::ArithF64,
            Prim::MaskToIdx,
            Prim::ValidityAnd,
        ] {
            assert!(!simd_body_on(SimdTier::Avx2, prim));
            assert_eq!(bitmap_crossover(SimdTier::Avx2, prim), None);
        }
    }
}
