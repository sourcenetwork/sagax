//! Helper kernels and arena-backed expression evaluation for the vectorized interpreter.

use sagax_core::{DataType, Dialect, Result, ScalarValue};
use sagax_data::vector::ColumnData;
use sagax_data::{
    ChunkArena, ColumnVector, DEFAULT_CHUNK_CAP, DataChunk, SelectionVector, StringView,
};
use sagax_plan::BinaryOp;
use sagax_plan::reference::eval_binary_non_null;
use sagax_simd::{CmpKind, SimdTable};

use super::eval_expr_chunk_in_arena;
use crate::bytecode::{ExprCode, RegInst};
use crate::state::NativeHooks;

/// Lightweight zero-copy view over a chunk's columns paired with a custom [`SelectionVector`].
pub(super) struct EvalView<'a> {
    pub(super) columns: &'a [ColumnVector],
    pub(super) row_count: usize,
    pub(super) selection: &'a SelectionVector,
}

impl<'a> EvalView<'a> {
    #[inline]
    pub(super) fn from_chunk(chunk: &'a DataChunk) -> Self {
        Self {
            columns: &chunk.columns,
            row_count: chunk.row_count,
            selection: &chunk.selection,
        }
    }

    #[inline]
    pub(super) fn with_selection(&self, selection: &'a SelectionVector) -> Self {
        Self {
            columns: self.columns,
            row_count: self.row_count,
            selection,
        }
    }
}

/// Evaluate `expr`, interning every long string/byte view (loaded or computed) into `target_arena`
/// so the returned [`ColumnVector`] never borrows from the source chunk's arena.
pub fn eval_expr_into_arena(
    expr: &ExprCode,
    chunk: &DataChunk,
    params: &[ScalarValue],
    dialect: &dyn Dialect,
    simd: &SimdTable,
    target_arena: &mut ChunkArena,
) -> Result<ColumnVector> {
    eval_expr_chunk_in_arena(expr, chunk, params, dialect, simd, target_arena, true)
}

/// Clone `col`, copying any non-inline [`StringView`]s into `arena` so `col` outlives its source.
pub(super) fn clone_reintern_views(col: &ColumnVector, arena: &mut ChunkArena) -> ColumnVector {
    match &col.data {
        ColumnData::String(views) => {
            let copied = views
                .iter()
                .map(|v| {
                    if v.is_inline() {
                        *v
                    } else {
                        StringView::from_arena(unsafe { v.as_bytes() }, arena)
                    }
                })
                .collect();
            ColumnVector {
                data_type: col.data_type.clone(),
                validity: col.validity.clone(),
                data: ColumnData::String(copied),
            }
        }
        ColumnData::Bytes(views) => {
            let copied = views
                .iter()
                .map(|v| {
                    if v.is_inline() {
                        *v
                    } else {
                        StringView::from_arena(unsafe { v.as_bytes() }, arena)
                    }
                })
                .collect();
            ColumnVector {
                data_type: col.data_type.clone(),
                validity: col.validity.clone(),
                data: ColumnData::Bytes(copied),
            }
        }
        ColumnData::List {
            offsets,
            child,
            elem_type,
        } => ColumnVector {
            data_type: col.data_type.clone(),
            validity: col.validity.clone(),
            data: ColumnData::List {
                offsets: offsets.clone(),
                child: Box::new(clone_reintern_views(child, arena)),
                elem_type: elem_type.clone(),
            },
        },
        _ => col.clone(),
    }
}

#[inline]
pub(super) fn try_eval_native_multi_filter(
    op_index: u16,
    predicates: &[ExprCode],
    chunk: &mut DataChunk,
    params: &[ScalarValue],
    native: &NativeHooks,
) -> bool {
    let Some(f) = native.multi_filter else {
        return false;
    };
    if native.multi_filter_op != Some(op_index)
        || !chunk.selection.is_flat()
        || chunk.row_count == 0
        || chunk.row_count > DEFAULT_CHUNK_CAP
        || chunk.columns.len() > 32
        || params.len() > 32
        || predicates.is_empty()
    {
        return false;
    }

    for pred in predicates {
        let [RegInst::FusedColCmpParam { col, op, param, .. }] = pred.insts.as_slice() else {
            return false;
        };
        let Some(c) = chunk.columns.get(*col as usize) else {
            return false;
        };
        if !c.validity.is_all_valid()
            || !matches!(c.data, ColumnData::Int64(_) | ColumnData::Timestamp(_))
        {
            return false;
        }
        let Some(p) = params.get(*param as usize) else {
            return false;
        };
        if !matches!(p, ScalarValue::Int64(_) | ScalarValue::Timestamp(_)) {
            return false;
        }
        if !matches!(
            op,
            BinaryOp::Eq
                | BinaryOp::StrictEq
                | BinaryOp::Ne
                | BinaryOp::Lt
                | BinaryOp::Le
                | BinaryOp::Gt
                | BinaryOp::Ge
        ) {
            return false;
        }
    }

    let mut col_ptrs = [core::ptr::null::<u8>(); 32];
    for (i, c) in chunk.columns.iter().enumerate() {
        if let ColumnData::Int64(v) | ColumnData::Timestamp(v) = &c.data {
            col_ptrs[i] = v.as_ptr().cast::<u8>();
        }
    }
    let mut param_vals = [0i64; 32];
    for (i, p) in params.iter().enumerate() {
        if let ScalarValue::Int64(v) | ScalarValue::Timestamp(v) = p {
            param_vals[i] = *v;
        }
    }
    let mut out_mask = [0u8; DEFAULT_CHUNK_CAP];
    let rc = unsafe {
        f(
            native.helpers_ptr,
            col_ptrs.as_ptr(),
            chunk.row_count,
            param_vals.as_ptr(),
            out_mask.as_mut_ptr(),
        )
    };
    if rc != 0 {
        return false;
    }

    let mut surviving = Vec::new();
    for (row, &keep) in out_mask[..chunk.row_count].iter().enumerate() {
        if keep != 0 {
            surviving.push(row as u16);
        }
    }
    chunk.selection.set_indices(&surviving);
    true
}

#[inline]
pub(super) fn try_eval_fused_filter_in_place(
    col: &ColumnVector,
    op: BinaryOp,
    param: &ScalarValue,
    selection: &mut SelectionVector,
    simd: &SimdTable,
) -> bool {
    let cmp_kind = match op {
        BinaryOp::Eq | BinaryOp::StrictEq => Some(CmpKind::Eq),
        BinaryOp::Ne => Some(CmpKind::Ne),
        BinaryOp::Lt => Some(CmpKind::Lt),
        BinaryOp::Le => Some(CmpKind::Le),
        BinaryOp::Gt => Some(CmpKind::Gt),
        BinaryOp::Ge => Some(CmpKind::Ge),
        _ => None,
    };
    let Some(ck) = cmp_kind else {
        return false;
    };

    if param.is_null() {
        if matches!(op, BinaryOp::StrictEq) {
            selection.filter_in_place(|row| !col.validity.is_valid(row));
        } else {
            selection.set_indices(&[]);
        }
        return true;
    }

    match (&col.data, param) {
        (
            ColumnData::Int64(vals) | ColumnData::Timestamp(vals),
            ScalarValue::Int64(p) | ScalarValue::Timestamp(p),
        ) => {
            if selection.is_flat() && col.validity.is_all_valid() {
                let mut matched = Vec::with_capacity(selection.len());
                (simd.filter_i64_param)(vals, ck, *p, &mut matched);
                selection.set_indices(&matched);
            } else {
                let p = *p;
                selection.filter_in_place(|row| {
                    col.validity.is_valid(row)
                        && match ck {
                            CmpKind::Eq => vals[row] == p,
                            CmpKind::Ne => vals[row] != p,
                            CmpKind::Lt => vals[row] < p,
                            CmpKind::Le => vals[row] <= p,
                            CmpKind::Gt => vals[row] > p,
                            CmpKind::Ge => vals[row] >= p,
                        }
                });
            }
            true
        }
        (ColumnData::Float64(vals), ScalarValue::Float64(p)) => {
            if selection.is_flat() && col.validity.is_all_valid() {
                let mut matched = Vec::with_capacity(selection.len());
                (simd.filter_f64_param)(vals, ck, *p, &mut matched);
                selection.set_indices(&matched);
            } else {
                selection.filter_in_place(|row| {
                    col.validity.is_valid(row) && cmp_ordering(vals[row].total_cmp(p), ck)
                });
            }
            true
        }
        (ColumnData::Bool(vals), ScalarValue::Bool(p)) => {
            let pb = u8::from(*p);
            selection.filter_in_place(|row| {
                col.validity.is_valid(row) && cmp_ordering(vals[row].cmp(&pb), ck)
            });
            true
        }
        (ColumnData::String(views) | ColumnData::Bytes(views), ScalarValue::String(s)) => {
            let pview = unsafe { StringView::from_borrowed(s.as_bytes()) };
            selection.filter_in_place(|row| {
                col.validity.is_valid(row) && unsafe { eval_view_cmp(&views[row], &pview, op) }
            });
            true
        }
        (ColumnData::String(views) | ColumnData::Bytes(views), ScalarValue::Bytes(b)) => {
            let pview = unsafe { StringView::from_borrowed(b) };
            selection.filter_in_place(|row| {
                col.validity.is_valid(row) && unsafe { eval_view_cmp(&views[row], &pview, op) }
            });
            true
        }
        _ => false,
    }
}

#[inline]
fn cmp_ordering(ord: core::cmp::Ordering, ck: CmpKind) -> bool {
    match ck {
        CmpKind::Eq => ord == core::cmp::Ordering::Equal,
        CmpKind::Ne => ord != core::cmp::Ordering::Equal,
        CmpKind::Lt => ord == core::cmp::Ordering::Less,
        CmpKind::Le => ord != core::cmp::Ordering::Greater,
        CmpKind::Gt => ord == core::cmp::Ordering::Greater,
        CmpKind::Ge => ord != core::cmp::Ordering::Less,
    }
}

#[inline]
pub(super) fn is_active_row(selection: &SelectionVector, row: usize) -> bool {
    if selection.is_flat() {
        row < selection.len()
    } else {
        selection
            .indices()
            .is_some_and(|idx| idx.contains(&(row as u16)))
    }
}

pub(super) fn eval_fused_col_cmp_param(
    col: &ColumnVector,
    op: BinaryOp,
    param: &ScalarValue,
    view: &EvalView<'_>,
    simd: &SimdTable,
) -> Result<ColumnVector> {
    let row_count = view.row_count;
    let mut out = ColumnVector::with_capacity(DataType::Bool, row_count);
    let cmp_kind = match op {
        BinaryOp::Eq => Some(CmpKind::Eq),
        BinaryOp::Ne => Some(CmpKind::Ne),
        BinaryOp::Lt => Some(CmpKind::Lt),
        BinaryOp::Le => Some(CmpKind::Le),
        BinaryOp::Gt => Some(CmpKind::Gt),
        BinaryOp::Ge => Some(CmpKind::Ge),
        _ => None,
    };

    if param.is_null() {
        for _ in 0..row_count {
            out.push_null();
        }
        return Ok(out);
    }

    match (&col.data, param, cmp_kind) {
        (
            ColumnData::Int64(vals) | ColumnData::Timestamp(vals),
            ScalarValue::Int64(p) | ScalarValue::Timestamp(p),
            Some(ck),
        ) if col.validity.is_all_valid() && view.selection.is_flat() => {
            let mut matched_idx = Vec::with_capacity(row_count);
            (simd.filter_i64_param)(vals, ck, *p, &mut matched_idx);
            let ColumnData::Bool(dst) = &mut out.data else {
                unreachable!();
            };
            dst.resize(row_count, 0);
            for idx in matched_idx {
                dst[idx as usize] = 1;
            }
            out.validity = sagax_data::ValidityBitmap::new_all_valid(row_count);
            Ok(out)
        }
        (ColumnData::Float64(vals), ScalarValue::Float64(p), Some(ck))
            if col.validity.is_all_valid() && view.selection.is_flat() =>
        {
            let mut matched_idx = Vec::with_capacity(row_count);
            (simd.filter_f64_param)(vals, ck, *p, &mut matched_idx);
            let ColumnData::Bool(dst) = &mut out.data else {
                unreachable!();
            };
            dst.resize(row_count, 0);
            for idx in matched_idx {
                dst[idx as usize] = 1;
            }
            out.validity = sagax_data::ValidityBitmap::new_all_valid(row_count);
            Ok(out)
        }
        (ColumnData::String(views) | ColumnData::Bytes(views), ScalarValue::String(s), _)
            if is_view_cmp_op(op) =>
        {
            eval_fused_view_cmp(col, views, s.as_bytes(), op, &mut out);
            Ok(out)
        }
        (ColumnData::String(views) | ColumnData::Bytes(views), ScalarValue::Bytes(b), _)
            if is_view_cmp_op(op) =>
        {
            eval_fused_view_cmp(col, views, b, op, &mut out);
            Ok(out)
        }
        _ => {
            let mut dummy_arena = ChunkArena::default();
            for row in 0..row_count {
                if !col.validity.is_valid(row) {
                    out.push_null();
                    continue;
                }
                let lv = unsafe { col.get_scalar(row) };
                let ord = lv.total_cmp(param);
                let hit = match op {
                    BinaryOp::Eq => ord == core::cmp::Ordering::Equal,
                    BinaryOp::Ne => ord != core::cmp::Ordering::Equal,
                    BinaryOp::Lt => ord == core::cmp::Ordering::Less,
                    BinaryOp::Le => ord != core::cmp::Ordering::Greater,
                    BinaryOp::Gt => ord == core::cmp::Ordering::Greater,
                    BinaryOp::Ge => ord != core::cmp::Ordering::Less,
                    _ => false,
                };
                out.push_scalar(&ScalarValue::Bool(hit), &mut dummy_arena)?;
            }
            Ok(out)
        }
    }
}

pub(super) fn eval_binary_vectors(
    l: &ColumnVector,
    op: BinaryOp,
    r: &ColumnVector,
    view: &EvalView<'_>,
    dialect: &dyn Dialect,
    simd: &SimdTable,
    arena: &mut ChunkArena,
) -> Result<ColumnVector> {
    let row_count = view.row_count;
    // Fast SIMD path for flat valid Float64 arithmetic.
    if l.validity.is_all_valid()
        && r.validity.is_all_valid()
        && view.selection.is_flat()
        && let (ColumnData::Float64(la), ColumnData::Float64(rb)) = (&l.data, &r.data)
        && matches!(op, BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul)
    {
        let mut out = ColumnVector::with_capacity(DataType::Float64, row_count);
        let ColumnData::Float64(dst) = &mut out.data else {
            unreachable!();
        };
        dst.resize(row_count, 0.0);
        match op {
            BinaryOp::Add => (simd.add_f64)(la, rb, dst),
            BinaryOp::Sub => (simd.sub_f64)(la, rb, dst),
            BinaryOp::Mul => (simd.mul_f64)(la, rb, dst),
            _ => {}
        }
        out.validity = sagax_data::ValidityBitmap::new_all_valid(row_count);
        return Ok(out);
    }

    // Fast path for StringView prefix-checked equality / comparison without full ScalarValue alloc.
    if let (
        ColumnData::String(ls) | ColumnData::Bytes(ls),
        ColumnData::String(rs) | ColumnData::Bytes(rs),
    ) = (&l.data, &r.data)
        && matches!(
            op,
            BinaryOp::Eq
                | BinaryOp::Ne
                | BinaryOp::StrictEq
                | BinaryOp::Lt
                | BinaryOp::Le
                | BinaryOp::Gt
                | BinaryOp::Ge
        )
    {
        let mut out = ColumnVector::with_capacity(DataType::Bool, row_count);
        for row in 0..row_count {
            if !is_active_row(view.selection, row)
                || !l.validity.is_valid(row)
                || !r.validity.is_valid(row)
            {
                out.push_null();
                continue;
            }
            let hit = unsafe { eval_view_cmp(&ls[row], &rs[row], op) };
            out.push_scalar(&ScalarValue::Bool(hit), arena)?;
        }
        return Ok(out);
    }

    let out_ty = match op {
        BinaryOp::And
        | BinaryOp::Or
        | BinaryOp::Eq
        | BinaryOp::Ne
        | BinaryOp::StrictEq
        | BinaryOp::Lt
        | BinaryOp::Le
        | BinaryOp::Gt
        | BinaryOp::Ge => DataType::Bool,
        _ => {
            if l.data_type == DataType::Float64 || r.data_type == DataType::Float64 {
                DataType::Float64
            } else {
                DataType::Int64
            }
        }
    };
    let mut out = ColumnVector::with_capacity(out_ty, row_count);
    for row in 0..row_count {
        if !is_active_row(view.selection, row) {
            out.push_null();
            continue;
        }
        let lv = unsafe { l.get_scalar(row) };
        let rv = unsafe { r.get_scalar(row) };
        match op {
            BinaryOp::And => {
                if matches!(lv, ScalarValue::Bool(false)) || matches!(rv, ScalarValue::Bool(false))
                {
                    out.push_scalar(&ScalarValue::Bool(false), arena)?;
                } else if matches!(lv, ScalarValue::Bool(true))
                    && matches!(rv, ScalarValue::Bool(true))
                {
                    out.push_scalar(&ScalarValue::Bool(true), arena)?;
                } else {
                    out.push_null();
                }
            }
            BinaryOp::Or => {
                if matches!(lv, ScalarValue::Bool(true)) || matches!(rv, ScalarValue::Bool(true)) {
                    out.push_scalar(&ScalarValue::Bool(true), arena)?;
                } else if matches!(lv, ScalarValue::Bool(false))
                    && matches!(rv, ScalarValue::Bool(false))
                {
                    out.push_scalar(&ScalarValue::Bool(false), arena)?;
                } else {
                    out.push_null();
                }
            }
            _ => {
                if lv.is_null() || rv.is_null() {
                    out.push_null();
                } else {
                    let v = eval_binary_non_null(dialect, op, &lv, &rv)?;
                    out.push_scalar(&v, arena)?;
                }
            }
        }
    }
    Ok(out)
}

#[inline]
fn is_view_cmp_op(op: BinaryOp) -> bool {
    matches!(
        op,
        BinaryOp::Eq
            | BinaryOp::StrictEq
            | BinaryOp::Ne
            | BinaryOp::Lt
            | BinaryOp::Le
            | BinaryOp::Gt
            | BinaryOp::Ge
    )
}

fn eval_fused_view_cmp(
    col: &ColumnVector,
    views: &[StringView],
    pbytes: &[u8],
    op: BinaryOp,
    out: &mut ColumnVector,
) {
    let pview = unsafe { StringView::from_borrowed(pbytes) };
    let ColumnData::Bool(dst) = &mut out.data else {
        unreachable!();
    };
    dst.reserve(views.len());
    for (row, view) in views.iter().enumerate() {
        if !col.validity.is_valid(row) {
            dst.push(0);
            out.validity.push(false);
        } else {
            let hit = unsafe { eval_view_cmp(view, &pview, op) };
            dst.push(u8::from(hit));
            out.validity.push(true);
        }
    }
}

unsafe fn eval_view_cmp(a: &StringView, b: &StringView, op: BinaryOp) -> bool {
    match op {
        BinaryOp::Eq | BinaryOp::StrictEq => unsafe { a.eq_bytes(b) },
        BinaryOp::Ne => !unsafe { a.eq_bytes(b) },
        BinaryOp::Lt => (unsafe { a.cmp_bytes(b) }) == core::cmp::Ordering::Less,
        BinaryOp::Le => (unsafe { a.cmp_bytes(b) }) != core::cmp::Ordering::Greater,
        BinaryOp::Gt => (unsafe { a.cmp_bytes(b) }) == core::cmp::Ordering::Greater,
        BinaryOp::Ge => (unsafe { a.cmp_bytes(b) }) != core::cmp::Ordering::Less,
        _ => false,
    }
}
