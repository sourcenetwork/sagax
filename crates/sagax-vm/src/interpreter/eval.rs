//! Vectorized expression evaluator over [`DataChunk`]s using O(1) selection bitsets,
//! `Dialect::eval_vector`, and pre-built `InList` / `Like` parameter lookup tables.

use sagax_core::{DataType, Dialect, Result, SagaxError, ScalarValue};
use sagax_data::{ChunkArena, ColumnVector, DataChunk};
use sagax_plan::UnaryOp;
use sagax_plan::reference::cast_value;
use sagax_simd::SimdTable;

use super::eval_ext::eval_extended_inst;
use super::helpers::{
    EvalView, clone_reintern_views, eval_binary_vectors, eval_fused_col_cmp_param, is_row_active,
    prepare_active_bitmap,
};
use super::prepared::PreparedParamTables;
use crate::bytecode::{ExprCode, RegInst};

/// Evaluate a compiled [`ExprCode`] over all active rows in `chunk`,
/// returning a [`ColumnVector`] aligned by physical row index `0..chunk.row_count`.
pub fn eval_expr_chunk(
    expr: &ExprCode,
    chunk: &DataChunk,
    params: &[ScalarValue],
    dialect: &dyn Dialect,
    simd: &SimdTable,
) -> Result<ColumnVector> {
    let mut scratch_arena = ChunkArena::default();
    eval_expr_chunk_in_arena(
        expr,
        chunk,
        params,
        dialect,
        simd,
        &mut scratch_arena,
        false,
    )
}

/// Evaluate `expr` over `chunk`, allocating newly produced strings/bytes in `scratch_arena`.
pub fn eval_expr_chunk_in_arena(
    expr: &ExprCode,
    chunk: &DataChunk,
    params: &[ScalarValue],
    dialect: &dyn Dialect,
    simd: &SimdTable,
    scratch_arena: &mut ChunkArena,
    copy_loaded_views: bool,
) -> Result<ColumnVector> {
    let mut tables = PreparedParamTables::default();
    let mut active_buf = Vec::new();
    eval_expr_view_with_tables(
        expr,
        &EvalView::from_chunk(chunk),
        params,
        dialect,
        simd,
        scratch_arena,
        copy_loaded_views,
        &mut tables,
        &mut active_buf,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn eval_expr_chunk_with_tables(
    expr: &ExprCode,
    chunk: &DataChunk,
    params: &[ScalarValue],
    dialect: &dyn Dialect,
    simd: &SimdTable,
    scratch_arena: &mut ChunkArena,
    copy_loaded_views: bool,
    tables: &mut PreparedParamTables,
    active_buf: &mut Vec<u64>,
) -> Result<ColumnVector> {
    eval_expr_view_with_tables(
        expr,
        &EvalView::from_chunk(chunk),
        params,
        dialect,
        simd,
        scratch_arena,
        copy_loaded_views,
        tables,
        active_buf,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn eval_expr_view_with_tables(
    expr: &ExprCode,
    view: &EvalView<'_>,
    params: &[ScalarValue],
    dialect: &dyn Dialect,
    simd: &SimdTable,
    scratch_arena: &mut ChunkArena,
    copy_loaded_views: bool,
    tables: &mut PreparedParamTables,
    active_buf: &mut Vec<u64>,
) -> Result<ColumnVector> {
    let row_count = view.row_count;
    let active_bmp = prepare_active_bitmap(view.selection, row_count, active_buf);
    let mut regs: Vec<ColumnVector> = expr
        .reg_types
        .iter()
        .map(|ty| ColumnVector::with_capacity(ty.clone(), row_count))
        .collect();

    for inst in &expr.insts {
        match inst {
            RegInst::LoadCol { dst, col } => {
                let src = &view.columns[*col as usize];
                regs[dst.0 as usize] = if copy_loaded_views {
                    clone_reintern_views(src, scratch_arena)
                } else {
                    src.clone()
                };
            }
            RegInst::LoadParam { dst, param } => {
                let mut vec =
                    ColumnVector::with_capacity(expr.reg_types[dst.0 as usize].clone(), row_count);
                let val = &params[*param as usize];
                for _ in 0..row_count {
                    vec.push_scalar(val, scratch_arena)?;
                }
                regs[dst.0 as usize] = vec;
            }
            RegInst::LoadNull { dst, ty } => {
                let mut vec = ColumnVector::with_capacity(ty.clone(), row_count);
                for _ in 0..row_count {
                    vec.push_null();
                }
                regs[dst.0 as usize] = vec;
            }
            RegInst::FusedColCmpParam {
                dst,
                col,
                op,
                param,
            } => {
                regs[dst.0 as usize] = eval_fused_col_cmp_param(
                    &view.columns[*col as usize],
                    *op,
                    &params[*param as usize],
                    view,
                    dialect,
                    simd,
                )?;
            }
            RegInst::FusedColCmpCol {
                dst,
                left_col,
                op,
                right_col,
            } => {
                let mut bin_bmp = Vec::new();
                regs[dst.0 as usize] = eval_binary_vectors(
                    &view.columns[*left_col as usize],
                    *op,
                    &view.columns[*right_col as usize],
                    view,
                    dialect,
                    simd,
                    scratch_arena,
                    &mut bin_bmp,
                )?;
            }
            RegInst::Binary {
                dst,
                op,
                left,
                right,
            } => {
                let mut bin_bmp = Vec::new();
                regs[dst.0 as usize] = eval_binary_vectors(
                    &regs[left.0 as usize],
                    *op,
                    &regs[right.0 as usize],
                    view,
                    dialect,
                    simd,
                    scratch_arena,
                    &mut bin_bmp,
                )?;
            }
            RegInst::Unary { dst, op, src } => {
                let s = &regs[src.0 as usize];
                let out_ty = expr.reg_types[dst.0 as usize].clone();
                let mut out = ColumnVector::with_capacity(out_ty, row_count);
                for row in 0..row_count {
                    if !is_row_active(active_bmp, row_count, row) {
                        out.push_null();
                        continue;
                    }
                    let sv = unsafe { s.get_scalar(row) };
                    let res = match op {
                        UnaryOp::IsNull => ScalarValue::Bool(sv.is_null()),
                        UnaryOp::IsNotNull => ScalarValue::Bool(!sv.is_null()),
                        UnaryOp::Not => match sv {
                            ScalarValue::Null => ScalarValue::Null,
                            ScalarValue::Bool(b) => ScalarValue::Bool(!b),
                            other => {
                                return Err(SagaxError::Execution(format!("NOT on {other:?}")));
                            }
                        },
                        UnaryOp::Neg => match sv {
                            ScalarValue::Null => ScalarValue::Null,
                            ScalarValue::Int64(i) => {
                                ScalarValue::Int64(i.checked_neg().ok_or_else(|| {
                                    SagaxError::Execution("negate overflow".to_owned())
                                })?)
                            }
                            ScalarValue::Float64(f) => ScalarValue::Float64(-f),
                            other => {
                                return Err(SagaxError::Execution(format!("NEG on {other:?}")));
                            }
                        },
                    };
                    out.push_scalar(&res, scratch_arena)?;
                }
                regs[dst.0 as usize] = out;
            }
            RegInst::InList {
                dst,
                src,
                list_param,
            } => {
                let s = &regs[src.0 as usize];
                let list_val = &params[*list_param as usize];
                let mut out = ColumnVector::with_capacity(DataType::Bool, row_count);
                for row in 0..row_count {
                    if !is_row_active(active_bmp, row_count, row) {
                        out.push_null();
                        continue;
                    }
                    let sv = unsafe { s.get_scalar(row) };
                    match tables.in_list_contains(*list_param, list_val, &sv, dialect)? {
                        Some(hit) => out.push_scalar(&ScalarValue::Bool(hit), scratch_arena)?,
                        None => out.push_null(),
                    }
                }
                regs[dst.0 as usize] = out;
            }
            RegInst::Like {
                dst,
                src,
                pattern_param,
                case_insensitive,
            } => {
                let s = &regs[src.0 as usize];
                let pat = &params[*pattern_param as usize];
                let mut out = ColumnVector::with_capacity(DataType::Bool, row_count);
                for row in 0..row_count {
                    if !is_row_active(active_bmp, row_count, row) {
                        out.push_null();
                        continue;
                    }
                    match unsafe { s.get_scalar(row) } {
                        ScalarValue::Null => out.push_null(),
                        ScalarValue::String(text) => {
                            if pat.is_null() {
                                out.push_null();
                            } else if let ScalarValue::String(_) = pat {
                                match tables.like_matches(
                                    *pattern_param,
                                    pat,
                                    *case_insensitive,
                                    &text,
                                ) {
                                    Some(hit) => {
                                        out.push_scalar(&ScalarValue::Bool(hit), scratch_arena)?;
                                    }
                                    None => out.push_null(),
                                }
                            } else {
                                return Err(SagaxError::Execution(format!(
                                    "Like pattern {pat:?} is not String"
                                )));
                            }
                        }
                        other => return Err(SagaxError::Execution(format!("Like on {other:?}"))),
                    }
                }
                regs[dst.0 as usize] = out;
            }
            RegInst::Cast { dst, src, target } => {
                let s = &regs[src.0 as usize];
                let mut out = ColumnVector::with_capacity(target.clone(), row_count);
                for row in 0..row_count {
                    if !is_row_active(active_bmp, row_count, row) {
                        out.push_null();
                        continue;
                    }
                    let sv = unsafe { s.get_scalar(row) };
                    let cv = cast_value(&sv, target)?;
                    out.push_scalar(&cv, scratch_arena)?;
                }
                regs[dst.0 as usize] = out;
            }
            RegInst::JsonPath { dst, src, path } => {
                let s = &regs[src.0 as usize];
                let mut out = ColumnVector::with_capacity(DataType::Json, row_count);
                for row in 0..row_count {
                    if !is_row_active(active_bmp, row_count, row) {
                        out.push_null();
                        continue;
                    }
                    match unsafe { s.get_scalar(row) } {
                        ScalarValue::Null => out.push_null(),
                        ScalarValue::Json(j) => match j.get_path(path) {
                            Some(found) => {
                                out.push_scalar(&ScalarValue::Json(found.clone()), scratch_arena)?;
                            }
                            None => out.push_null(),
                        },
                        other => {
                            return Err(SagaxError::Execution(format!("JsonPath on {other:?}")));
                        }
                    }
                }
                regs[dst.0 as usize] = out;
            }
            RegInst::JsonHasKey {
                dst,
                src,
                key_param,
            } => {
                let s = &regs[src.0 as usize];
                let kp = &params[*key_param as usize];
                let mut out = ColumnVector::with_capacity(DataType::Bool, row_count);
                for row in 0..row_count {
                    if !is_row_active(active_bmp, row_count, row) {
                        out.push_null();
                        continue;
                    }
                    match (unsafe { s.get_scalar(row) }, kp) {
                        (ScalarValue::Null, _) | (_, ScalarValue::Null) => out.push_null(),
                        (ScalarValue::Json(j), ScalarValue::String(k)) => {
                            out.push_scalar(&ScalarValue::Bool(j.has_key(k)), scratch_arena)?;
                        }
                        (other, _) => {
                            return Err(SagaxError::Execution(format!("JsonHasKey on {other:?}")));
                        }
                    }
                }
                regs[dst.0 as usize] = out;
            }
            RegInst::JsonContains {
                dst,
                src,
                needle_param,
            } => {
                let s = &regs[src.0 as usize];
                let np = &params[*needle_param as usize];
                let mut out = ColumnVector::with_capacity(DataType::Bool, row_count);
                for row in 0..row_count {
                    if !is_row_active(active_bmp, row_count, row) {
                        out.push_null();
                        continue;
                    }
                    match (unsafe { s.get_scalar(row) }, np) {
                        (ScalarValue::Null, _) | (_, ScalarValue::Null) => out.push_null(),
                        (ScalarValue::Json(j), ScalarValue::Json(n)) => {
                            out.push_scalar(&ScalarValue::Bool(j.contains(n)), scratch_arena)?;
                        }
                        (other, _) => {
                            return Err(SagaxError::Execution(format!(
                                "JsonContains on {other:?}"
                            )));
                        }
                    }
                }
                regs[dst.0 as usize] = out;
            }
            RegInst::JsonContainedIn {
                dst,
                src,
                container_param,
            } => {
                let s = &regs[src.0 as usize];
                let cp = &params[*container_param as usize];
                let mut out = ColumnVector::with_capacity(DataType::Bool, row_count);
                for row in 0..row_count {
                    if !is_row_active(active_bmp, row_count, row) {
                        out.push_null();
                        continue;
                    }
                    match (unsafe { s.get_scalar(row) }, cp) {
                        (ScalarValue::Null, _) | (_, ScalarValue::Null) => out.push_null(),
                        (ScalarValue::Json(j), ScalarValue::Json(c)) => {
                            out.push_scalar(&ScalarValue::Bool(c.contains(&j)), scratch_arena)?;
                        }
                        (other, _) => {
                            return Err(SagaxError::Execution(format!(
                                "JsonContainedIn on {other:?}"
                            )));
                        }
                    }
                }
                regs[dst.0 as usize] = out;
            }
            other => eval_extended_inst(
                other,
                expr,
                &mut regs,
                view,
                active_bmp,
                params,
                dialect,
                simd,
                scratch_arena,
                copy_loaded_views,
                tables,
            )?,
        }
    }

    Ok(regs.swap_remove(expr.result_reg.0 as usize))
}
