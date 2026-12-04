//! Plain-loop kernels for a column against a scalar argument (the compiler vectorizes them).

use core::cmp::Ordering;

use sagax_core::types::canon_f64_cmp;
use sagax_core::{DataType, ScalarValue};
use sagax_data::vector::ColumnData;
use sagax_data::{ColumnVector, StringView};
use sagax_plan::BinaryOp;
use sagax_simd::CmpKind;

use super::helpers::{eval_view_cmp, is_row_active, op_to_cmp_kind};
use super::pool::begin;

/// The kind that gives the same answer with its operands swapped.
fn swapped(ck: CmpKind) -> CmpKind {
    match ck {
        CmpKind::Lt => CmpKind::Gt,
        CmpKind::Le => CmpKind::Ge,
        CmpKind::Gt => CmpKind::Lt,
        CmpKind::Ge => CmpKind::Le,
        other => other,
    }
}

#[inline(always)]
fn fill_cmp<T: Copy>(vals: &[T], d: &mut Vec<u8>, ck: CmpKind, ord: impl Fn(T) -> Ordering) {
    match ck {
        CmpKind::Eq => d.extend(vals.iter().map(|&a| u8::from(ord(a) == Ordering::Equal))),
        CmpKind::Ne => d.extend(vals.iter().map(|&a| u8::from(ord(a) != Ordering::Equal))),
        CmpKind::Lt => d.extend(vals.iter().map(|&a| u8::from(ord(a) == Ordering::Less))),
        CmpKind::Le => d.extend(vals.iter().map(|&a| u8::from(ord(a) != Ordering::Greater))),
        CmpKind::Gt => d.extend(vals.iter().map(|&a| u8::from(ord(a) == Ordering::Greater))),
        CmpKind::Ge => d.extend(vals.iter().map(|&a| u8::from(ord(a) != Ordering::Less))),
    }
}

/// Fill `d` with `f(a)` per value and report whether any step overflowed.
#[inline(always)]
fn fill_checked(vals: &[i64], d: &mut [i64], f: impl Fn(i64) -> (i64, bool)) -> bool {
    let mut overflow = false;
    for (o, &a) in d.iter_mut().zip(vals) {
        let (x, flag) = f(a);
        *o = x;
        overflow |= flag;
    }
    overflow
}

/// Compute `col op param` (`param op col` when `param_left`) over rows `0..row_count` into `dst`.
///
/// The caller guarantees every row is active and `col` has no nulls. Returns `false` when the
/// case is not covered, or when an arithmetic step overflowed, so the generic path produces the
/// result or reports the error; `dst` is then unspecified.
pub(super) fn col_scalar(
    col: &ColumnVector,
    param: &ScalarValue,
    param_left: bool,
    op: BinaryOp,
    row_count: usize,
    dst: &mut ColumnVector,
) -> bool {
    let n = row_count;
    match (&col.data, param) {
        (ColumnData::Int64(vals), ScalarValue::Int64(p))
            if vals.len() >= n && matches!(op, BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul) =>
        {
            let p = *p;
            begin(dst, &DataType::Int64);
            let ColumnData::Int64(d) = &mut dst.data else {
                return false;
            };
            d.resize(n, 0);
            let vals = &vals[..n];
            let overflow = match (op, param_left) {
                (BinaryOp::Add, _) => fill_checked(vals, d, |a| a.overflowing_add(p)),
                (BinaryOp::Mul, _) => fill_checked(vals, d, |a| a.overflowing_mul(p)),
                (_, false) => fill_checked(vals, d, |a| a.overflowing_sub(p)),
                (_, true) => fill_checked(vals, d, |a| p.overflowing_sub(a)),
            };
            dst.validity.resize(n, true);
            !overflow
        }
        (ColumnData::Float64(vals), ScalarValue::Float64(p))
            if vals.len() >= n && matches!(op, BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul) =>
        {
            let p = *p;
            begin(dst, &DataType::Float64);
            let ColumnData::Float64(d) = &mut dst.data else {
                return false;
            };
            d.resize(n, 0.0);
            let it = d.iter_mut().zip(&vals[..n]);
            match (op, param_left) {
                (BinaryOp::Add, _) => it.for_each(|(o, &a)| *o = a + p),
                (BinaryOp::Mul, _) => it.for_each(|(o, &a)| *o = a * p),
                (_, false) => it.for_each(|(o, &a)| *o = a - p),
                (_, true) => it.for_each(|(o, &a)| *o = p - a),
            }
            dst.validity.resize(n, true);
            true
        }
        (
            ColumnData::Int64(vals) | ColumnData::Timestamp(vals),
            ScalarValue::Int64(p) | ScalarValue::Timestamp(p),
        ) if vals.len() >= n => {
            let Some(ck) = op_to_cmp_kind(op) else {
                return false;
            };
            let ck = if param_left { swapped(ck) } else { ck };
            let p = *p;
            begin(dst, &DataType::Bool);
            let ColumnData::Bool(d) = &mut dst.data else {
                return false;
            };
            fill_cmp(&vals[..n], d, ck, |a| a.cmp(&p));
            dst.validity.resize(n, true);
            true
        }
        (ColumnData::Float64(vals), ScalarValue::Float64(p)) if vals.len() >= n => {
            let Some(ck) = op_to_cmp_kind(op) else {
                return false;
            };
            let ck = if param_left { swapped(ck) } else { ck };
            let p = *p;
            begin(dst, &DataType::Bool);
            let ColumnData::Bool(d) = &mut dst.data else {
                return false;
            };
            fill_cmp(&vals[..n], d, ck, |a| canon_f64_cmp(a, p));
            dst.validity.resize(n, true);
            true
        }
        _ => false,
    }
}

/// Compare a string or bytes column with a scalar's bytes row by row; inactive and null rows
/// are null.
#[allow(clippy::too_many_arguments)]
pub(super) fn view_cmp_scalar(
    col: &ColumnVector,
    views: &[StringView],
    pbytes: &[u8],
    param_left: bool,
    op: BinaryOp,
    active: Option<&[u64]>,
    row_count: usize,
    dst: &mut ColumnVector,
) {
    begin(dst, &DataType::Bool);
    let ColumnData::Bool(d) = &mut dst.data else {
        return;
    };
    // SAFETY: `pbytes` outlives this call, and the column's views are live during evaluation.
    let pview = unsafe { StringView::from_borrowed(pbytes) };
    d.reserve(row_count);
    for (row, view) in views.iter().enumerate().take(row_count) {
        if !is_row_active(active, row_count, row) || !col.validity.is_valid(row) {
            d.push(0);
            dst.validity.push(false);
            continue;
        }
        // SAFETY: `view` belongs to `col`, whose backing memory is live for the evaluation, and
        // `pview` borrows `pbytes`, which outlives the loop.
        let hit = unsafe {
            if param_left {
                eval_view_cmp(&pview, view, op)
            } else {
                eval_view_cmp(view, &pview, op)
            }
        };
        d.push(u8::from(hit));
        dst.validity.push(true);
    }
}
