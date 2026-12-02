//! Portable scalar baseline implementations of all vector primitives.

use core::cmp::Ordering;

use sagax_core::types::canon_f64_cmp;
use sagax_core::{Result, SagaxError, SimdTier};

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

/// Scalar fused `i64` parameter comparison producing matching row indices (clamped to `u16::MAX`).
pub fn filter_i64_param(vals: &[i64], op: CmpKind, param: i64, out_idx: &mut Vec<u16>) {
    out_idx.clear();
    let n = vals.len().min(u16::MAX as usize);
    for (i, &v) in vals[..n].iter().enumerate() {
        if cmp_i64_op(v, param, op) {
            out_idx.push(i as u16);
        }
    }
}

/// Scalar fused `f64` parameter comparison matching [`canon_f64_cmp`] producing row indices.
pub fn filter_f64_param(vals: &[f64], op: CmpKind, param: f64, out_idx: &mut Vec<u16>) {
    out_idx.clear();
    let n = vals.len().min(u16::MAX as usize);
    for (i, &v) in vals[..n].iter().enumerate() {
        if cmp_f64_op(v, param, op) {
            out_idx.push(i as u16);
        }
    }
}

/// Scalar fused `i64` parameter comparison producing a dense LSB-first bitmap.
pub fn filter_i64_param_bitmap(vals: &[i64], op: CmpKind, param: i64, out_words: &mut [u64]) {
    for w in out_words.iter_mut() {
        *w = 0;
    }
    for (i, &v) in vals.iter().enumerate() {
        let w = i / 64;
        if w >= out_words.len() {
            break;
        }
        if cmp_i64_op(v, param, op) {
            out_words[w] |= 1u64 << (i % 64);
        }
    }
}

/// Scalar fused `f64` parameter comparison producing a dense LSB-first bitmap.
pub fn filter_f64_param_bitmap(vals: &[f64], op: CmpKind, param: f64, out_words: &mut [u64]) {
    for w in out_words.iter_mut() {
        *w = 0;
    }
    for (i, &v) in vals.iter().enumerate() {
        let w = i / 64;
        if w >= out_words.len() {
            break;
        }
        if cmp_f64_op(v, param, op) {
            out_words[w] |= 1u64 << (i % 64);
        }
    }
}

/// Scalar two-column `i64` comparison `a[i] <op> b[i]`.
pub fn filter_i64_col(a: &[i64], op: CmpKind, b: &[i64], out_idx: &mut Vec<u16>) {
    out_idx.clear();
    let n = a.len().min(b.len()).min(u16::MAX as usize);
    for i in 0..n {
        if cmp_i64_op(a[i], b[i], op) {
            out_idx.push(i as u16);
        }
    }
}

/// Scalar two-column `f64` comparison `a[i] <op> b[i]`.
pub fn filter_f64_col(a: &[f64], op: CmpKind, b: &[f64], out_idx: &mut Vec<u16>) {
    out_idx.clear();
    let n = a.len().min(b.len()).min(u16::MAX as usize);
    for i in 0..n {
        if cmp_f64_op(a[i], b[i], op) {
            out_idx.push(i as u16);
        }
    }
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
    for &idx in selection {
        if let Some(&v) = vals.get(idx as usize)
            && cmp_i64_op(v, param, op)
        {
            out_idx.push(idx);
        }
    }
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
    for &idx in selection {
        if let Some(&v) = vals.get(idx as usize)
            && cmp_f64_op(v, param, op)
        {
            out_idx.push(idx);
        }
    }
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
