//! The gate that decides which body serves each primitive on each CPU tier.
//!
//! One rule for every primitive: a SIMD body stays on only where the per-primitive microbench
//! (`benches/benches/primitives.rs`) does not measure it slower than the scalar body outside the
//! spread, under both builds; where it does, an entry with `simd_on: false` switches it off and
//! the table keeps the scalar body, which is always there. A bitmap crossover is entered only
//! where measured. An entry is added with the bench line and the decisions row that justify it.
//! The table below starts empty: nothing is measured yet, so every tier body is on and no
//! crossover is entered.

use sagax_core::{CostClass, SimdTier};

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::prim::PrimTable;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::prim::scalar_prim_table;

/// The tiers a CI machine runs against the scalar tier on every pull request: SSE2 and AVX2 on
/// Linux x86_64, NEON on Linux aarch64 and macOS arm64 (`.github/workflows/pbt.yml`). AVX-512
/// stays out until a CI machine that always has it runs it, and `simd128` until a browser job
/// does. Every tier body is on until a measured entry switches it off, so the entries of a tier
/// outside this list are what keeps its slower bodies off.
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

/// Every measured entry. Empty: nothing is measured yet, so every tier body is on.
pub const ENTRIES: &[GateEntry] = &[];

/// The entry for `prim` on `tier`, if one was measured.
pub fn entry(tier: SimdTier, prim: Prim) -> Option<&'static GateEntry> {
    ENTRIES.iter().find(|e| e.tier == tier && e.prim == prim)
}

/// Whether the SIMD body of `prim` is on for `tier`: true unless a measured entry switches it off.
pub fn simd_body_on(tier: SimdTier, prim: Prim) -> bool {
    entry(tier, prim).is_none_or(|e| e.simd_on)
}

/// The table of `tier`: the entries of `simd` where the gate has the body on, the scalar entries
/// where it does not.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(crate) fn pick(tier: SimdTier, simd: PrimTable) -> PrimTable {
    let scalar = scalar_prim_table();
    let on = |prim| simd_body_on(tier, prim);
    PrimTable {
        cmp_i64: if on(Prim::CmpI64) {
            simd.cmp_i64
        } else {
            scalar.cmp_i64
        },
        cmp_f64: if on(Prim::CmpF64) {
            simd.cmp_f64
        } else {
            scalar.cmp_f64
        },
        arith_i64: if on(Prim::ArithI64) {
            simd.arith_i64
        } else {
            scalar.arith_i64
        },
        arith_f64: if on(Prim::ArithF64) {
            simd.arith_f64
        } else {
            scalar.arith_f64
        },
        mask_to_idx: if on(Prim::MaskToIdx) {
            simd.mask_to_idx
        } else {
            scalar.mask_to_idx
        },
        validity_and: if on(Prim::ValidityAnd) {
            simd.validity_and
        } else {
            scalar.validity_and
        },
    }
}

/// The IN short-list length of every measured tier. Empty: nothing is measured yet, so no tier
/// scans a list linearly and every IN list takes the table probe. NEON and `simd128` stay out
/// until a machine measures them (question 4 of the primitives plan, option A).
pub const SHORT_LISTS: &[(SimdTier, usize)] = &[];

/// The longest IN list a probe on `tier` scans item by item instead of hashing: the measured
/// entry of the tier, `0` (never) when none was entered.
pub fn short_list(tier: SimdTier) -> usize {
    SHORT_LISTS
        .iter()
        .find(|(t, _)| *t == tier)
        .map_or(0, |(_, n)| *n)
}

/// The cost of one row of each dialect cost class, relative to a cheap one, used to weigh the
/// rows a filter part drops when the parts are reordered.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CostWeights {
    /// A cheap part.
    pub cheap: f64,
    /// A medium part.
    pub medium: f64,
    /// An expensive part.
    pub expensive: f64,
}

/// The weights of every tier until a microbench entry gives one its own.
pub const DEFAULT_WEIGHTS: CostWeights = CostWeights {
    cheap: 1.0,
    medium: 4.0,
    expensive: 16.0,
};

/// Every measured per-tier weight. Empty: nothing is measured yet, so every tier holds
/// [`DEFAULT_WEIGHTS`] and no part order changes.
pub const WEIGHTS: &[(SimdTier, CostWeights)] = &[];

/// The weights of `tier`.
pub fn cost_weights(tier: SimdTier) -> CostWeights {
    WEIGHTS
        .iter()
        .find(|(t, _)| *t == tier)
        .map_or(DEFAULT_WEIGHTS, |(_, w)| *w)
}

/// The weight of one row of `class` on `tier`.
pub fn cost_weight(tier: SimdTier, class: CostClass) -> f64 {
    let w = cost_weights(tier);
    match class {
        CostClass::Cheap => w.cheap,
        CostClass::Medium => w.medium,
        CostClass::Expensive => w.expensive,
    }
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
        assert!(
            ci_tested(SimdTier::Sse2) && ci_tested(SimdTier::Avx2) && ci_tested(SimdTier::Neon)
        );
        assert!(!ci_tested(SimdTier::Avx512) && !ci_tested(SimdTier::Simd128));
        assert!(on_this_target(SimdTier::Scalar));
    }

    #[test]
    fn weights_hold_one_four_sixteen_until_measured() {
        for tier in [SimdTier::Scalar, SimdTier::Avx2, SimdTier::Neon] {
            assert_eq!(cost_weight(tier, CostClass::Cheap), 1.0);
            assert_eq!(cost_weight(tier, CostClass::Medium), 4.0);
            assert_eq!(cost_weight(tier, CostClass::Expensive), 16.0);
        }
    }

    #[test]
    fn every_tier_body_is_on_until_an_entry_switches_it_off() {
        for prim in [
            Prim::CmpI64,
            Prim::CmpF64,
            Prim::ArithI64,
            Prim::ArithF64,
            Prim::MaskToIdx,
            Prim::ValidityAnd,
        ] {
            assert!(simd_body_on(SimdTier::Avx2, prim));
            assert_eq!(bitmap_crossover(SimdTier::Avx2, prim), None);
        }
    }
}
