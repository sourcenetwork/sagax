//! Aggregate primitives: Count, Sum, Avg, Min and Max over fixed-width columns, each in a grouped
//! form (`out[gids[row]]` is updated) and a reduction form (one state is updated), with a
//! selection and validity, and no `ScalarValue` anywhere.
//!
//! Row contract: `sel` (when given) lists distinct row indices in increasing order, `None`
//! selects rows `0..len`; a NULL row (a clear bit of `valid`) is skipped by every primitive; a
//! row outside `vals` or, in the grouped form, outside `gids` is skipped; a group id outside
//! `out` fails the call. A state is updated in place, so a chunk's updates compose with the
//! previous chunks'.
//!
//! Orders: Float64 sums and averages add in row order on every tier, so a result is bit-equal to
//! the sequential fold of the reference; Int64 sums, counts, Min and Max are order free. An Int64
//! sum keeps an exact `i128` total (fewer than 2^64 values of 64 bits cannot overflow it) and
//! never touches an `f64`.
//!
//! Every tier table holds [`SCALAR`]: a body for a SIMD tier is added only where it is measured
//! faster than these loops, and each must equal them (`tests/agg_primitives.rs`).

use core::cmp::Ordering;

use sagax_core::types::canon_f64_cmp;
use sagax_core::{Result, SagaxError};

use crate::hash::ValidBits;

/// Running Int64 sum: an exact `i128` total in two words (so the state needs no 16-byte
/// alignment) and the count of values added.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct SumInt {
    /// Low 64 bits of the total.
    pub lo: u64,
    /// High 64 bits of the total.
    pub hi: u64,
    /// Values added.
    pub count: u64,
}

impl SumInt {
    /// The exact total.
    #[inline(always)]
    pub fn total(&self) -> i128 {
        ((u128::from(self.hi) << 64) | u128::from(self.lo)) as i128
    }

    /// Add `x` to the total (wrapping at 2^127, which no sum of Int64 values reaches).
    #[inline(always)]
    pub fn add(&mut self, x: i128) {
        let t = self.total().wrapping_add(x) as u128;
        self.lo = t as u64;
        self.hi = (t >> 64) as u64;
    }
}

/// Running Float64 sum (or the sum of an Avg): the `f64` total in row order and the count of
/// values added.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct SumF64 {
    /// Total in row order.
    pub sum: f64,
    /// Values added.
    pub count: u64,
}

/// Running Sum of an input that holds both Int64 and Float64 values: the exact Int64 total, the
/// `f64` total of every value in row order, whether a Float64 was seen, and the count.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct SumMixed {
    /// Low 64 bits of the Int64 total.
    pub lo: u64,
    /// High 64 bits of the Int64 total.
    pub hi: u64,
    /// Every value (an Int64 as `f64`) in row order.
    pub float: f64,
    /// 1 once a Float64 value was added, else 0.
    pub has_float: u64,
    /// Values added.
    pub count: u64,
}

impl SumMixed {
    /// The exact total of the Int64 values.
    #[inline(always)]
    pub fn int_total(&self) -> i128 {
        ((u128::from(self.hi) << 64) | u128::from(self.lo)) as i128
    }

    #[inline(always)]
    fn add_int(&mut self, x: i64) {
        let t = self.int_total().wrapping_add(i128::from(x)) as u128;
        self.lo = t as u64;
        self.hi = (t >> 64) as u64;
        self.float += x as f64;
        self.count += 1;
    }
}

/// A running Int64 or Timestamp extreme: valid once a value was seen.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct ExtI64 {
    /// The extreme; meaningful only when `valid` is 1.
    pub val: i64,
    /// 1 once a value was seen, else 0.
    pub valid: u64,
}

/// A running Float64 extreme under the canonical total order (`-0.0` equals `0.0`, every NaN
/// equal and greatest): valid once a value was seen.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct ExtF64 {
    /// The extreme; meaningful only when `valid` is 1.
    pub val: f64,
    /// 1 once a value was seen, else 0.
    pub valid: u64,
}

/// Grouped count: `(rows, validity, selection, gids, counts)`. A row counts when selected and
/// valid; `rows` is the chunk's row count.
pub type CountGrouped =
    fn(usize, Option<ValidBits<'_>>, Option<&[u16]>, &[u32], &mut [i64]) -> Result<()>;
/// Reduction count: `(rows, validity, selection, count)`.
pub type CountReduce = fn(usize, Option<ValidBits<'_>>, Option<&[u16]>, &mut i64);
/// Grouped primitive over a column: `(values, validity, selection, gids, states)`; row `r` updates
/// `states[gids[r]]`.
pub type Grouped<T, S> =
    fn(&[T], Option<ValidBits<'_>>, Option<&[u16]>, &[u32], &mut [S]) -> Result<()>;
/// Reduction primitive over a column: `(values, validity, selection, state)`.
pub type Reduce<T, S> = fn(&[T], Option<ValidBits<'_>>, Option<&[u16]>, &mut S);

/// The aggregate primitives of one tier.
#[derive(Clone, Copy, Debug)]
pub struct AggPrims {
    /// Grouped Count of selected valid rows (Count(*) passes no validity).
    pub count_grouped: CountGrouped,
    /// Reduction form of `count_grouped`.
    pub count_reduce: CountReduce,
    /// Grouped Int64 (or Timestamp) Sum in `i128`.
    pub sum_int_grouped: Grouped<i64, SumInt>,
    /// Reduction form of `sum_int_grouped`.
    pub sum_int_reduce: Reduce<i64, SumInt>,
    /// Grouped Float64 Sum in row order.
    pub sum_f64_grouped: Grouped<f64, SumF64>,
    /// Reduction form of `sum_f64_grouped`.
    pub sum_f64_reduce: Reduce<f64, SumF64>,
    /// Grouped Avg of an Int64 input: each value added as `f64` in row order.
    pub avg_int_grouped: Grouped<i64, SumF64>,
    /// Reduction form of `avg_int_grouped`.
    pub avg_int_reduce: Reduce<i64, SumF64>,
    /// Grouped Int64 values of a Sum whose input can hold both types.
    pub sum_mixed_int_grouped: Grouped<i64, SumMixed>,
    /// Reduction form of `sum_mixed_int_grouped`.
    pub sum_mixed_int_reduce: Reduce<i64, SumMixed>,
    /// Grouped Float64 values of a Sum whose input can hold both types.
    pub sum_mixed_f64_grouped: Grouped<f64, SumMixed>,
    /// Reduction form of `sum_mixed_f64_grouped`.
    pub sum_mixed_f64_reduce: Reduce<f64, SumMixed>,
    /// Grouped Int64 (or Timestamp) Min.
    pub min_int_grouped: Grouped<i64, ExtI64>,
    /// Reduction form of `min_int_grouped`.
    pub min_int_reduce: Reduce<i64, ExtI64>,
    /// Grouped Int64 (or Timestamp) Max.
    pub max_int_grouped: Grouped<i64, ExtI64>,
    /// Reduction form of `max_int_grouped`.
    pub max_int_reduce: Reduce<i64, ExtI64>,
    /// Grouped Float64 Min under the canonical total order.
    pub min_f64_grouped: Grouped<f64, ExtF64>,
    /// Reduction form of `min_f64_grouped`.
    pub min_f64_reduce: Reduce<f64, ExtF64>,
    /// Grouped Float64 Max under the canonical total order.
    pub max_f64_grouped: Grouped<f64, ExtF64>,
    /// Reduction form of `max_f64_grouped`.
    pub max_f64_reduce: Reduce<f64, ExtF64>,
}

/// The portable bodies, held by every tier table.
// vertexia: no SIMD tier has its own body; a grouped form is a scatter that a vector unit does not
// speed up, and the reduction loops here are left to the compiler. A tier gets a body for a
// reduction only where a microbench line shows it faster than this one.
pub const SCALAR: AggPrims = AggPrims {
    count_grouped,
    count_reduce,
    sum_int_grouped,
    sum_int_reduce,
    sum_f64_grouped,
    sum_f64_reduce,
    avg_int_grouped,
    avg_int_reduce,
    sum_mixed_int_grouped,
    sum_mixed_int_reduce,
    sum_mixed_f64_grouped,
    sum_mixed_f64_reduce,
    min_int_grouped: ext_int_grouped::<false>,
    min_int_reduce: ext_int_reduce::<false>,
    max_int_grouped: ext_int_grouped::<true>,
    max_int_reduce: ext_int_reduce::<true>,
    min_f64_grouped: ext_f64_grouped::<false>,
    min_f64_reduce: ext_f64_reduce::<false>,
    max_f64_grouped: ext_f64_grouped::<true>,
    max_f64_reduce: ext_f64_reduce::<true>,
};

/// Call `f(row)` for each selected valid row among `n`, in row order.
#[inline(always)]
fn rows(n: usize, valid: Option<ValidBits<'_>>, sel: Option<&[u16]>, mut f: impl FnMut(usize)) {
    match (sel, valid) {
        (None, None) => (0..n).for_each(f),
        (None, Some(v)) => (0..n).filter(|&i| v.get(i)).for_each(f),
        (Some(s), None) => s.iter().for_each(|&i| f(usize::from(i))),
        (Some(s), Some(v)) => s
            .iter()
            .map(|&i| usize::from(i))
            .filter(|&i| v.get(i))
            .for_each(f),
    }
}

fn bad_group() -> SagaxError {
    SagaxError::Execution("a group id is outside the group table".to_owned())
}

#[inline(always)]
fn grouped<T: Copy, S>(
    vals: &[T],
    valid: Option<ValidBits<'_>>,
    sel: Option<&[u16]>,
    gids: &[u32],
    out: &mut [S],
    mut f: impl FnMut(&mut S, T),
) -> Result<()> {
    let mut bad = false;
    rows(vals.len(), valid, sel, |row| {
        if let (Some(&v), Some(&g)) = (vals.get(row), gids.get(row)) {
            match out.get_mut(g as usize) {
                Some(st) => f(st, v),
                None => bad = true,
            }
        }
    });
    if bad { Err(bad_group()) } else { Ok(()) }
}

#[inline(always)]
fn reduce<T: Copy, S>(
    vals: &[T],
    valid: Option<ValidBits<'_>>,
    sel: Option<&[u16]>,
    st: &mut S,
    mut f: impl FnMut(&mut S, T),
) {
    rows(vals.len(), valid, sel, |row| {
        if let Some(&v) = vals.get(row) {
            f(st, v);
        }
    });
}

/// Scalar grouped Count.
pub fn count_grouped(
    n: usize,
    valid: Option<ValidBits<'_>>,
    sel: Option<&[u16]>,
    gids: &[u32],
    out: &mut [i64],
) -> Result<()> {
    let mut bad = false;
    rows(n, valid, sel, |row| {
        if let Some(&g) = gids.get(row) {
            match out.get_mut(g as usize) {
                Some(c) => *c += 1,
                None => bad = true,
            }
        }
    });
    if bad { Err(bad_group()) } else { Ok(()) }
}

/// Scalar reduction Count.
pub fn count_reduce(n: usize, valid: Option<ValidBits<'_>>, sel: Option<&[u16]>, out: &mut i64) {
    if valid.is_none() {
        *out += sel.map_or(n, |s| s.len()) as i64;
        return;
    }
    let mut c = 0i64;
    rows(n, valid, sel, |_| c += 1);
    *out += c;
}

/// The exact `i128` sum of a dense slice: the low 32 bits of each value add as `u64` and the
/// high 32 as `i64`, neither of which can overflow below 2^30 values, so the loop vectorizes.
fn dense_sum(vals: &[i64]) -> i128 {
    vals.chunks(1 << 30).fold(0i128, |total, chunk| {
        let (lo, hi) = chunk.iter().fold((0u64, 0i64), |(l, h), &v| {
            (l + (v as u64 & 0xffff_ffff), h + (v >> 32))
        });
        total + i128::from(lo) + (i128::from(hi) << 32)
    })
}

/// Scalar grouped Int64 Sum.
pub fn sum_int_grouped(
    vals: &[i64],
    valid: Option<ValidBits<'_>>,
    sel: Option<&[u16]>,
    gids: &[u32],
    out: &mut [SumInt],
) -> Result<()> {
    grouped(vals, valid, sel, gids, out, |st, v| {
        st.add(i128::from(v));
        st.count += 1;
    })
}

/// Scalar reduction Int64 Sum.
pub fn sum_int_reduce(
    vals: &[i64],
    valid: Option<ValidBits<'_>>,
    sel: Option<&[u16]>,
    st: &mut SumInt,
) {
    if valid.is_none() && sel.is_none() {
        st.add(dense_sum(vals));
        st.count += vals.len() as u64;
        return;
    }
    let (mut total, mut count) = (0i128, 0u64);
    rows(vals.len(), valid, sel, |row| {
        if let Some(&v) = vals.get(row) {
            total += i128::from(v);
            count += 1;
        }
    });
    st.add(total);
    st.count += count;
}

/// Scalar grouped Float64 Sum.
pub fn sum_f64_grouped(
    vals: &[f64],
    valid: Option<ValidBits<'_>>,
    sel: Option<&[u16]>,
    gids: &[u32],
    out: &mut [SumF64],
) -> Result<()> {
    grouped(vals, valid, sel, gids, out, |st, v| {
        st.sum += v;
        st.count += 1;
    })
}

/// Scalar reduction Float64 Sum: one running total, added in row order.
pub fn sum_f64_reduce(
    vals: &[f64],
    valid: Option<ValidBits<'_>>,
    sel: Option<&[u16]>,
    st: &mut SumF64,
) {
    let (mut sum, mut count) = (st.sum, 0u64);
    rows(vals.len(), valid, sel, |row| {
        if let Some(&v) = vals.get(row) {
            sum += v;
            count += 1;
        }
    });
    st.sum = sum;
    st.count += count;
}

/// Scalar grouped Avg of an Int64 input.
pub fn avg_int_grouped(
    vals: &[i64],
    valid: Option<ValidBits<'_>>,
    sel: Option<&[u16]>,
    gids: &[u32],
    out: &mut [SumF64],
) -> Result<()> {
    grouped(vals, valid, sel, gids, out, |st, v| {
        st.sum += v as f64;
        st.count += 1;
    })
}

/// Scalar reduction Avg of an Int64 input.
pub fn avg_int_reduce(
    vals: &[i64],
    valid: Option<ValidBits<'_>>,
    sel: Option<&[u16]>,
    st: &mut SumF64,
) {
    let (mut sum, mut count) = (st.sum, 0u64);
    rows(vals.len(), valid, sel, |row| {
        if let Some(&v) = vals.get(row) {
            sum += v as f64;
            count += 1;
        }
    });
    st.sum = sum;
    st.count += count;
}

/// Scalar grouped Int64 values of a mixed Sum.
pub fn sum_mixed_int_grouped(
    vals: &[i64],
    valid: Option<ValidBits<'_>>,
    sel: Option<&[u16]>,
    gids: &[u32],
    out: &mut [SumMixed],
) -> Result<()> {
    grouped(vals, valid, sel, gids, out, |st, v| st.add_int(v))
}

/// Scalar reduction Int64 values of a mixed Sum.
pub fn sum_mixed_int_reduce(
    vals: &[i64],
    valid: Option<ValidBits<'_>>,
    sel: Option<&[u16]>,
    st: &mut SumMixed,
) {
    reduce(vals, valid, sel, st, |st, v| st.add_int(v));
}

#[inline(always)]
fn add_float(st: &mut SumMixed, v: f64) {
    st.float += v;
    st.has_float = 1;
    st.count += 1;
}

/// Scalar grouped Float64 values of a mixed Sum.
pub fn sum_mixed_f64_grouped(
    vals: &[f64],
    valid: Option<ValidBits<'_>>,
    sel: Option<&[u16]>,
    gids: &[u32],
    out: &mut [SumMixed],
) -> Result<()> {
    grouped(vals, valid, sel, gids, out, add_float)
}

/// Scalar reduction Float64 values of a mixed Sum.
pub fn sum_mixed_f64_reduce(
    vals: &[f64],
    valid: Option<ValidBits<'_>>,
    sel: Option<&[u16]>,
    st: &mut SumMixed,
) {
    reduce(vals, valid, sel, st, add_float);
}

#[inline(always)]
fn ext_int(st: &mut ExtI64, v: i64, max: bool) {
    if st.valid == 0 || (if max { v > st.val } else { v < st.val }) {
        *st = ExtI64 { val: v, valid: 1 };
    }
}

/// Scalar grouped Int64 Min (`MAX` false) or Max (`MAX` true).
pub fn ext_int_grouped<const MAX: bool>(
    vals: &[i64],
    valid: Option<ValidBits<'_>>,
    sel: Option<&[u16]>,
    gids: &[u32],
    out: &mut [ExtI64],
) -> Result<()> {
    grouped(vals, valid, sel, gids, out, |st, v| ext_int(st, v, MAX))
}

/// Scalar reduction Int64 Min (`MAX` false) or Max (`MAX` true).
pub fn ext_int_reduce<const MAX: bool>(
    vals: &[i64],
    valid: Option<ValidBits<'_>>,
    sel: Option<&[u16]>,
    st: &mut ExtI64,
) {
    reduce(vals, valid, sel, st, |st, v| ext_int(st, v, MAX));
}

#[inline(always)]
fn ext_f64(st: &mut ExtF64, v: f64, max: bool) {
    let want = if max {
        Ordering::Greater
    } else {
        Ordering::Less
    };
    if st.valid == 0 || canon_f64_cmp(v, st.val) == want {
        *st = ExtF64 { val: v, valid: 1 };
    }
}

/// Scalar grouped Float64 Min (`MAX` false) or Max (`MAX` true), first value wins a tie.
pub fn ext_f64_grouped<const MAX: bool>(
    vals: &[f64],
    valid: Option<ValidBits<'_>>,
    sel: Option<&[u16]>,
    gids: &[u32],
    out: &mut [ExtF64],
) -> Result<()> {
    grouped(vals, valid, sel, gids, out, |st, v| ext_f64(st, v, MAX))
}

/// Scalar reduction Float64 Min (`MAX` false) or Max (`MAX` true).
pub fn ext_f64_reduce<const MAX: bool>(
    vals: &[f64],
    valid: Option<ValidBits<'_>>,
    sel: Option<&[u16]>,
    st: &mut ExtF64,
) {
    reduce(vals, valid, sel, st, |st, v| ext_f64(st, v, MAX));
}
