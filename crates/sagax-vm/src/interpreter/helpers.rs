//! Helper kernels and arena-backed expression evaluation for the vectorized interpreter.

use sagax_core::{DataType, Dialect, Result, ScalarValue};
use sagax_data::vector::ColumnData;
use sagax_data::{ChunkArena, ColumnVector, DataChunk, StringView};
use sagax_plan::BinaryOp;
use sagax_plan::reference::eval_binary_non_null;
use sagax_simd::{CmpKind, SimdTable};

use super::eval_expr_chunk_in_arena;
use crate::bytecode::ExprCode;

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
pub(super) fn is_active_row(chunk: &DataChunk, row: usize) -> bool {
    if chunk.selection.is_flat() {
        row < chunk.selection.len()
    } else {
        chunk
            .selection
            .indices()
            .is_some_and(|idx| idx.contains(&(row as u16)))
    }
}

pub(super) fn eval_fused_col_cmp_param(
    col: &ColumnVector,
    op: BinaryOp,
    param: &ScalarValue,
    chunk: &DataChunk,
    simd: &SimdTable,
) -> Result<ColumnVector> {
    let row_count = chunk.row_count;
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
        ) if col.validity.is_all_valid() && chunk.selection.is_flat() => {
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
            if col.validity.is_all_valid() && chunk.selection.is_flat() =>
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
    chunk: &DataChunk,
    dialect: &dyn Dialect,
    simd: &SimdTable,
    arena: &mut ChunkArena,
) -> Result<ColumnVector> {
    let row_count = chunk.row_count;
    // Fast SIMD path for flat valid Float64 arithmetic.
    if l.validity.is_all_valid()
        && r.validity.is_all_valid()
        && chunk.selection.is_flat()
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
            if !is_active_row(chunk, row) || !l.validity.is_valid(row) || !r.validity.is_valid(row)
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
        if !is_active_row(chunk, row) {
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
