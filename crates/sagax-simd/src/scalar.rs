//! Portable scalar baseline implementations of all vector primitives.

use sagax_core::SimdTier;

use crate::{CmpKind, SimdTable};

/// Return the portable scalar [`SimdTable`].
pub const fn scalar_table() -> SimdTable {
    SimdTable {
        tier: SimdTier::Scalar,
        add_i64,
        sub_i64,
        mul_i64,
        add_f64,
        sub_f64,
        mul_f64,
        filter_i64_param,
        filter_f64_param,
        filter_i64_param_bitmap,
        bitmap_and,
        bitmap_or,
        sum_i64,
        min_i64,
        max_i64,
        sum_f64,
        dot_f32,
        euclidean_f32,
        cosine_f32,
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

/// Scalar fused `i64` parameter comparison producing matching row indices.
pub fn filter_i64_param(vals: &[i64], op: CmpKind, param: i64, out_idx: &mut Vec<u16>) {
    out_idx.clear();
    for (i, &v) in vals.iter().enumerate() {
        let hit = match op {
            CmpKind::Eq => v == param,
            CmpKind::Ne => v != param,
            CmpKind::Lt => v < param,
            CmpKind::Le => v <= param,
            CmpKind::Gt => v > param,
            CmpKind::Ge => v >= param,
        };
        if hit {
            out_idx.push(i as u16);
        }
    }
}

/// Scalar fused `f64` parameter comparison producing matching row indices.
pub fn filter_f64_param(vals: &[f64], op: CmpKind, param: f64, out_idx: &mut Vec<u16>) {
    out_idx.clear();
    for (i, &v) in vals.iter().enumerate() {
        let hit = match op {
            CmpKind::Eq => v == param,
            CmpKind::Ne => v != param,
            CmpKind::Lt => v < param,
            CmpKind::Le => v <= param,
            CmpKind::Gt => v > param,
            CmpKind::Ge => v >= param,
        };
        if hit {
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
        let hit = match op {
            CmpKind::Eq => v == param,
            CmpKind::Ne => v != param,
            CmpKind::Lt => v < param,
            CmpKind::Le => v <= param,
            CmpKind::Gt => v > param,
            CmpKind::Ge => v >= param,
        };
        if hit {
            out_words[w] |= 1u64 << (i % 64);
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
