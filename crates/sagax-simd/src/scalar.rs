//! Portable scalar baseline implementations of all vector primitives.

use core::cmp::Ordering;

use sagax_core::types::canon_f64_cmp;
use sagax_core::{Result, SagaxError, SimdTier};

use crate::hash::{hash_bool, hash_f64, hash_i64, hash_ts, hash_view};
use crate::{CmpKind, SimdTable};

/// Return the portable scalar [`SimdTable`].
pub const fn scalar_table() -> SimdTable {
    SimdTable {
        tier: SimdTier::Scalar,
        add_i64,
        sub_i64,
        mul_i64,
        checked_add_i64,
        checked_sub_i64,
        checked_mul_i64,
        add_f64,
        sub_f64,
        mul_f64,
        filter_i64_param,
        filter_f64_param,
        filter_i64_param_bitmap,
        filter_f64_param_bitmap,
        filter_i64_col,
        filter_f64_col,
        filter_i64_selected,
        filter_f64_selected,
        bitmap_and,
        bitmap_or,
        sum_i64,
        min_i64,
        max_i64,
        sum_f64,
        min_f64,
        max_f64,
        dot_f32,
        euclidean_f32,
        cosine_f32,
        hash_i64,
        hash_f64,
        hash_ts,
        hash_bool,
        hash_view,
    }
}

/// Evaluate canonical comparison between two `i64` values.
#[inline]
pub fn cmp_i64_op(v: i64, p: i64, op: CmpKind) -> bool {
    match op {
        CmpKind::Eq => v == p,
        CmpKind::Ne => v != p,
        CmpKind::Lt => v < p,
        CmpKind::Le => v <= p,
        CmpKind::Gt => v > p,
        CmpKind::Ge => v >= p,
    }
}

/// Evaluate canonical comparison between two `f64` values matching [`canon_f64_cmp`].
#[inline]
pub fn cmp_f64_op(v: f64, p: f64, op: CmpKind) -> bool {
    let ord = canon_f64_cmp(v, p);
    match op {
        CmpKind::Eq => ord == Ordering::Equal,
        CmpKind::Ne => ord != Ordering::Equal,
        CmpKind::Lt => ord == Ordering::Less,
        CmpKind::Le => ord != Ordering::Greater,
        CmpKind::Gt => ord == Ordering::Greater,
        CmpKind::Ge => ord != Ordering::Less,
    }
}

/// Scalar wrapping `i64` addition.
pub fn add_i64(a: &[i64], b: &[i64], out: &mut [i64]) {
    let n = a.len().min(b.len()).min(out.len());
    for i in 0..n {
        out[i] = a[i].wrapping_add(b[i]);
    }
}

/// Scalar wrapping `i64` subtraction.
pub fn sub_i64(a: &[i64], b: &[i64], out: &mut [i64]) {
    let n = a.len().min(b.len()).min(out.len());
    for i in 0..n {
        out[i] = a[i].wrapping_sub(b[i]);
    }
}

/// Scalar wrapping `i64` multiplication.
pub fn mul_i64(a: &[i64], b: &[i64], out: &mut [i64]) {
    let n = a.len().min(b.len()).min(out.len());
    for i in 0..n {
        out[i] = a[i].wrapping_mul(b[i]);
    }
}

/// Scalar checked `i64` addition returning an execution error on signed overflow.
pub fn checked_add_i64(a: &[i64], b: &[i64], out: &mut [i64]) -> Result<()> {
    let n = a.len().min(b.len()).min(out.len());
    for i in 0..n {
        out[i] = a[i]
            .checked_add(b[i])
            .ok_or_else(|| SagaxError::Execution("integer add overflow".to_owned()))?;
    }
    Ok(())
}

/// Scalar checked `i64` subtraction returning an execution error on signed overflow.
pub fn checked_sub_i64(a: &[i64], b: &[i64], out: &mut [i64]) -> Result<()> {
    let n = a.len().min(b.len()).min(out.len());
    for i in 0..n {
        out[i] = a[i]
            .checked_sub(b[i])
            .ok_or_else(|| SagaxError::Execution("integer sub overflow".to_owned()))?;
    }
    Ok(())
}

/// Scalar checked `i64` multiplication returning an execution error on signed overflow.
pub fn checked_mul_i64(a: &[i64], b: &[i64], out: &mut [i64]) -> Result<()> {
    let n = a.len().min(b.len()).min(out.len());
    for i in 0..n {
        out[i] = a[i]
            .checked_mul(b[i])
            .ok_or_else(|| SagaxError::Execution("integer mul overflow".to_owned()))?;
    }
    Ok(())
}

/// Scalar `f64` addition.
pub fn add_f64(a: &[f64], b: &[f64], out: &mut [f64]) {
    let n = a.len().min(b.len()).min(out.len());
    for i in 0..n {
        out[i] = a[i] + b[i];
    }
}

/// Scalar `f64` subtraction.
pub fn sub_f64(a: &[f64], b: &[f64], out: &mut [f64]) {
    let n = a.len().min(b.len()).min(out.len());
    for i in 0..n {
        out[i] = a[i] - b[i];
    }
}

/// Scalar `f64` multiplication.
pub fn mul_f64(a: &[f64], b: &[f64], out: &mut [f64]) {
    let n = a.len().min(b.len()).min(out.len());
    for i in 0..n {
        out[i] = a[i] * b[i];
    }
}

/// Run `$run($args..., cmp)` with `cmp` a closure over [`CmpKind`] fixed per arm, so the
/// comparison kind is decided once per call and every arm is a monomorphic row loop.
macro_rules! with_cmp {
    ($cmp_fn:ident, $op:expr, $run:ident($($arg:expr),* $(,)?)) => {
        match $op {
            CmpKind::Eq => $run($($arg,)* |a, b| $cmp_fn(a, b, CmpKind::Eq)),
            CmpKind::Ne => $run($($arg,)* |a, b| $cmp_fn(a, b, CmpKind::Ne)),
            CmpKind::Lt => $run($($arg,)* |a, b| $cmp_fn(a, b, CmpKind::Lt)),
            CmpKind::Le => $run($($arg,)* |a, b| $cmp_fn(a, b, CmpKind::Le)),
            CmpKind::Gt => $run($($arg,)* |a, b| $cmp_fn(a, b, CmpKind::Gt)),
            CmpKind::Ge => $run($($arg,)* |a, b| $cmp_fn(a, b, CmpKind::Ge)),
        }
    };
}

/// Append each candidate index of `it` whose flag is set, without a branch on the flag and
/// without a capacity test per row: room for every candidate is reserved once.
///
/// # Safety
/// `it` yields at most `it.len()` items.
#[inline(always)]
unsafe fn emit(out: &mut Vec<u16>, it: impl ExactSizeIterator<Item = (u16, bool)>) {
    let n = it.len();
    out.reserve(n);
    let len = out.len();
    let base = out.as_mut_ptr();
    let mut k = len;
    for (idx, hit) in it {
        // SAFETY: `it` yields at most `n` items (caller contract), so `k - len` stays below
        // `n` and `len + n` was reserved above, so `k < capacity`.
        unsafe { base.add(k).write(idx) };
        k += usize::from(hit);
    }
    // SAFETY: slots `len..k` were written above and `k <= len + n <= capacity`.
    unsafe { out.set_len(k) };
}

#[inline(always)]
fn param_idx<T: Copy>(
    vals: &[T],
    start: usize,
    param: T,
    out: &mut Vec<u16>,
    cmp: impl Fn(T, T) -> bool,
) {
    // SAFETY: the iterator is built only from std slice iterators (Iter, Zip, Enumerate,
    // Map), whose len is exact.
    unsafe {
        emit(
            out,
            vals[start..]
                .iter()
                .enumerate()
                .map(|(j, &v)| ((start + j) as u16, cmp(v, param))),
        )
    }
}

#[inline(always)]
fn col_idx<T: Copy>(
    a: &[T],
    b: &[T],
    start: usize,
    out: &mut Vec<u16>,
    cmp: impl Fn(T, T) -> bool,
) {
    // SAFETY: the iterator is built only from std slice iterators (Iter, Zip, Enumerate,
    // Map), whose len is exact.
    unsafe {
        emit(
            out,
            a[start..]
                .iter()
                .zip(&b[start..])
                .enumerate()
                .map(|(j, (&x, &y))| ((start + j) as u16, cmp(x, y))),
        )
    }
}

#[inline(always)]
fn selected_idx<T: Copy>(
    vals: &[T],
    selection: &[u16],
    param: T,
    out: &mut Vec<u16>,
    cmp: impl Fn(T, T) -> bool,
) {
    // SAFETY: the iterator is built only from std slice iterators (Iter, Zip, Enumerate,
    // Map), whose len is exact.
    unsafe {
        emit(
            out,
            selection
                .iter()
                .map(|&idx| (idx, vals.get(idx as usize).is_some_and(|&v| cmp(v, param)))),
        )
    }
}

#[inline(always)]
fn param_bitmap<T: Copy>(vals: &[T], param: T, out_words: &mut [u64], cmp: impl Fn(T, T) -> bool) {
    let mut chunks = vals.chunks(64);
    for w in out_words.iter_mut() {
        *w = match chunks.next() {
            Some(chunk) => chunk
                .iter()
                .enumerate()
                .fold(0u64, |word, (b, &v)| word | (u64::from(cmp(v, param)) << b)),
            None => 0,
        };
    }
}

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[inline(always)]
fn param_bits_from<T: Copy>(
    vals: &[T],
    start: usize,
    param: T,
    out_words: &mut [u64],
    cmp: impl Fn(T, T) -> bool,
) {
    let end = vals.len().min(out_words.len().saturating_mul(64));
    if start >= end {
        return;
    }
    for (off, &v) in vals[start..end].iter().enumerate() {
        let idx = start + off;
        out_words[idx / 64] |= u64::from(cmp(v, param)) << (idx % 64);
    }
}

#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[inline(always)]
fn fix_lanes(
    mut mask: u32,
    lanes: u32,
    a: impl Fn(usize) -> f64,
    b: impl Fn(usize) -> f64,
    cmp: impl Fn(f64, f64) -> bool,
) -> u32 {
    let mut rest = lanes;
    while rest != 0 {
        let lane = rest.trailing_zeros() as usize;
        rest &= rest - 1;
        let bit = 1u32 << lane;
        mask = (mask & !bit) | (u32::from(cmp(a(lane), b(lane))) << lane);
    }
    mask
}

/// Append to `out` the indices `start..vals.len()` of `vals` matching `v <op> param` (SIMD tail).
pub(crate) fn append_i64_param(
    vals: &[i64],
    start: usize,
    op: CmpKind,
    param: i64,
    out: &mut Vec<u16>,
) {
    with_cmp!(cmp_i64_op, op, param_idx(vals, start, param, out))
}

/// Append to `out` the indices `start..vals.len()` of `vals` matching `v <op> param` (SIMD tail).
pub(crate) fn append_f64_param(
    vals: &[f64],
    start: usize,
    op: CmpKind,
    param: f64,
    out: &mut Vec<u16>,
) {
    with_cmp!(cmp_f64_op, op, param_idx(vals, start, param, out))
}

/// Append to `out` the indices `start..a.len()` where `a[i] <op> b[i]` (SIMD tail).
pub(crate) fn append_i64_col(a: &[i64], b: &[i64], start: usize, op: CmpKind, out: &mut Vec<u16>) {
    with_cmp!(cmp_i64_op, op, col_idx(a, b, start, out))
}

/// Append to `out` the indices `start..a.len()` where `a[i] <op> b[i]` (SIMD tail).
pub(crate) fn append_f64_col(a: &[f64], b: &[f64], start: usize, op: CmpKind, out: &mut Vec<u16>) {
    with_cmp!(cmp_f64_op, op, col_idx(a, b, start, out))
}

/// OR into `out_words` the bits of rows `start..` matching `v <op> param` (SIMD tail).
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(crate) fn or_i64_param_bits(
    vals: &[i64],
    start: usize,
    op: CmpKind,
    param: i64,
    out_words: &mut [u64],
) {
    with_cmp!(
        cmp_i64_op,
        op,
        param_bits_from(vals, start, param, out_words)
    )
}

/// OR into `out_words` the bits of rows `start..` matching `v <op> param` (SIMD tail).
#[cfg(target_arch = "x86_64")]
pub(crate) fn or_f64_param_bits(
    vals: &[f64],
    start: usize,
    op: CmpKind,
    param: f64,
    out_words: &mut [u64],
) {
    with_cmp!(
        cmp_f64_op,
        op,
        param_bits_from(vals, start, param, out_words)
    )
}

/// Replace the `lanes` bits of `mask` by the canonical `f64` comparison of `a(lane) <op> b(lane)`,
/// for lanes where a vector compare cannot follow [`canon_f64_cmp`] (NaN).
#[inline(always)]
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(crate) fn fix_f64_lanes(
    mask: u32,
    lanes: u32,
    a: impl Fn(usize) -> f64,
    b: impl Fn(usize) -> f64,
    op: CmpKind,
) -> u32 {
    with_cmp!(cmp_f64_op, op, fix_lanes(mask, lanes, a, b))
}

/// Scalar fused `i64` parameter comparison producing matching row indices (clamped to `u16::MAX`).
pub fn filter_i64_param(vals: &[i64], op: CmpKind, param: i64, out_idx: &mut Vec<u16>) {
    out_idx.clear();
    let n = vals.len().min(u16::MAX as usize);
    append_i64_param(&vals[..n], 0, op, param, out_idx);
}

/// Scalar fused `f64` parameter comparison matching [`canon_f64_cmp`] producing row indices.
pub fn filter_f64_param(vals: &[f64], op: CmpKind, param: f64, out_idx: &mut Vec<u16>) {
    out_idx.clear();
    let n = vals.len().min(u16::MAX as usize);
    append_f64_param(&vals[..n], 0, op, param, out_idx);
}

/// Scalar fused `i64` parameter comparison producing a dense LSB-first bitmap.
pub fn filter_i64_param_bitmap(vals: &[i64], op: CmpKind, param: i64, out_words: &mut [u64]) {
    with_cmp!(cmp_i64_op, op, param_bitmap(vals, param, out_words))
}

/// Scalar fused `f64` parameter comparison producing a dense LSB-first bitmap.
pub fn filter_f64_param_bitmap(vals: &[f64], op: CmpKind, param: f64, out_words: &mut [u64]) {
    with_cmp!(cmp_f64_op, op, param_bitmap(vals, param, out_words))
}

/// Scalar two-column `i64` comparison `a[i] <op> b[i]`.
pub fn filter_i64_col(a: &[i64], op: CmpKind, b: &[i64], out_idx: &mut Vec<u16>) {
    out_idx.clear();
    let n = a.len().min(b.len()).min(u16::MAX as usize);
    append_i64_col(&a[..n], &b[..n], 0, op, out_idx);
}

/// Scalar two-column `f64` comparison `a[i] <op> b[i]`.
pub fn filter_f64_col(a: &[f64], op: CmpKind, b: &[f64], out_idx: &mut Vec<u16>) {
    out_idx.clear();
    let n = a.len().min(b.len()).min(u16::MAX as usize);
    append_f64_col(&a[..n], &b[..n], 0, op, out_idx);
}

/// Filter only pre-selected `selection` indices in `vals`, outputting matching row indices.
pub fn filter_i64_selected(
    vals: &[i64],
    selection: &[u16],
    op: CmpKind,
    param: i64,
    out_idx: &mut Vec<u16>,
) {
    out_idx.clear();
    with_cmp!(
        cmp_i64_op,
        op,
        selected_idx(vals, selection, param, out_idx)
    )
}

/// Filter only pre-selected `selection` indices in `vals`, outputting matching row indices.
pub fn filter_f64_selected(
    vals: &[f64],
    selection: &[u16],
    op: CmpKind,
    param: f64,
    out_idx: &mut Vec<u16>,
) {
    out_idx.clear();
    with_cmp!(
        cmp_f64_op,
        op,
        selected_idx(vals, selection, param, out_idx)
    )
}

/// Scalar bitwise AND over bitmap words.
pub fn bitmap_and(dst: &mut [u64], src: &[u64]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d &= s;
    }
}

/// Scalar bitwise OR over bitmap words.
pub fn bitmap_or(dst: &mut [u64], src: &[u64]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d |= s;
    }
}

/// Scalar wrapping `i64` sum.
pub fn sum_i64(vals: &[i64]) -> i64 {
    vals.iter().copied().fold(0i64, i64::wrapping_add)
}

/// Scalar `i64` minimum.
pub fn min_i64(vals: &[i64]) -> Option<i64> {
    vals.iter().copied().min()
}

/// Scalar `i64` maximum.
pub fn max_i64(vals: &[i64]) -> Option<i64> {
    vals.iter().copied().max()
}

/// Scalar `f64` sum.
pub fn sum_f64(vals: &[f64]) -> f64 {
    vals.iter().copied().sum()
}

/// Scalar `f64` minimum using canonical total order.
pub fn min_f64(vals: &[f64]) -> Option<f64> {
    vals.iter().copied().min_by(|a, b| canon_f64_cmp(*a, *b))
}

/// Scalar `f64` maximum using canonical total order.
pub fn max_f64(vals: &[f64]) -> Option<f64> {
    vals.iter().copied().max_by(|a, b| canon_f64_cmp(*a, *b))
}

/// Scalar `f32` dot product accumulated in `f64`.
pub fn dot_f32(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| f64::from(x) * f64::from(y))
        .sum()
}

/// Scalar `f32` Euclidean distance accumulated in `f64`.
pub fn euclidean_f32(a: &[f32], b: &[f32]) -> f64 {
    let sq: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = f64::from(x) - f64::from(y);
            d * d
        })
        .sum();
    sq.sqrt()
}

/// Scalar `f32` cosine distance (`1.0 - cosine_similarity`) accumulated in `f64`.
pub fn cosine_f32(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let fx = f64::from(x);
        let fy = f64::from(y);
        dot += fx * fy;
        na += fx * fx;
        nb += fy * fy;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom == 0.0 {
        1.0
    } else {
        1.0 - (dot / denom)
    }
}
