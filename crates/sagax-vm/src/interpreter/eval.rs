//! Vectorized expression evaluator over [`DataChunk`]s using O(1) selection bitsets,
//! `Dialect::eval_vector`, and pre-built `InList` / `Like` parameter lookup tables.
//!
//! A register that only loads a column or an argument is a borrowed operand; computed registers
//! live in pooled [`ExprScratch`] storage and the result is written into the caller's column.

use sagax_core::{DataType, Dialect, ParamValue, Result, SagaxError, ScalarValue};
use sagax_data::vector::ColumnData;
use sagax_data::{ChunkArena, ColumnVector, DataChunk};
use sagax_plan::UnaryOp;
use sagax_plan::reference::cast_value;
use sagax_simd::SimdTable;

use super::args::{Args, ParamCache};
use super::eval_ext::eval_extended_inst;
use super::helpers::{
    EvalView, broadcast_into, copy_column_into, eval_binary_into, eval_fused_col_cmp_param,
    is_row_active, prepare_active_bitmap,
};
use super::pool::{ExprScratch, NestBufs, RegFile, RegKind, begin, nested_count, placeholder};
use super::prepared::PreparedParamTables;
use super::prims::{self, PrimBufs};
use crate::bytecode::{ExprCode, RegId, RegInst};

/// Evaluate a compiled [`ExprCode`] over all active rows in `chunk`,
/// returning a [`ColumnVector`] aligned by physical row index `0..chunk.row_count`.
pub fn eval_expr_chunk(
    expr: &ExprCode,
    chunk: &DataChunk,
    params: &[ParamValue<'_>],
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
///
/// Builds its own `IN` and `LIKE` tables per call; a driver that evaluates many chunks passes its
/// run's tables to [`eval_expr_chunk_with_tables`] instead.
pub fn eval_expr_chunk_in_arena(
    expr: &ExprCode,
    chunk: &DataChunk,
    params: &[ParamValue<'_>],
    dialect: &dyn Dialect,
    simd: &SimdTable,
    scratch_arena: &mut ChunkArena,
    copy_loaded_views: bool,
) -> Result<ColumnVector> {
    let mut cache = ParamCache::default();
    cache.reset(params.len());
    eval_expr_chunk_with_tables(
        expr,
        chunk,
        cache.args(params),
        dialect,
        simd,
        scratch_arena,
        copy_loaded_views,
        &mut PreparedParamTables::default(),
    )
}

/// [`eval_expr_chunk_in_arena`] with the caller's parameter tables, built once per run.
#[allow(clippy::too_many_arguments)]
pub fn eval_expr_chunk_with_tables(
    expr: &ExprCode,
    chunk: &DataChunk,
    params: Args<'_>,
    dialect: &dyn Dialect,
    simd: &SimdTable,
    scratch_arena: &mut ChunkArena,
    copy_loaded_views: bool,
    tables: &mut PreparedParamTables,
) -> Result<ColumnVector> {
    eval_nested(
        expr,
        &EvalView::from_chunk(chunk),
        params,
        dialect,
        simd,
        scratch_arena,
        copy_loaded_views,
        tables,
    )
}

/// Evaluate `expr` over `chunk` into `out` using the pooled storage in `scratch`.
///
/// `out` is overwritten (its buffers may be exchanged with the pool). Strings the expression
/// computes go to `arena`; with `intern_views`, long views of a bare loaded column are copied
/// into `arena` too, so the result never borrows from the chunk's own arena.
#[allow(clippy::too_many_arguments)]
pub fn eval_expr_into(
    expr: &ExprCode,
    chunk: &DataChunk,
    params: Args<'_>,
    dialect: &dyn Dialect,
    simd: &SimdTable,
    scratch: &mut ExprScratch,
    tables: &mut PreparedParamTables,
    arena: &mut ChunkArena,
    intern_views: bool,
    out: &mut ColumnVector,
) -> Result<()> {
    eval_core(
        expr,
        &EvalView::from_chunk(chunk),
        params,
        &mut EvalCtx {
            scratch,
            tables,
            arena,
            dialect,
            simd,
            intern_views,
        },
        out,
    )
}

/// Evaluate a filter predicate into the pooled Bool register of `scratch` and borrow it.
#[allow(clippy::too_many_arguments)]
pub(super) fn eval_pred_into<'s>(
    expr: &ExprCode,
    chunk: &DataChunk,
    params: Args<'_>,
    dialect: &dyn Dialect,
    simd: &SimdTable,
    scratch: &'s mut ExprScratch,
    tables: &mut PreparedParamTables,
    arena: &mut ChunkArena,
) -> Result<&'s ColumnVector> {
    let mut out = core::mem::replace(&mut scratch.result, placeholder());
    let res = eval_expr_into(
        expr, chunk, params, dialect, simd, scratch, tables, arena, false, &mut out,
    );
    scratch.result = out;
    res.map(|()| &scratch.result)
}

/// Everything one evaluation needs besides the expression, its view and its output.
pub(super) struct EvalCtx<'s> {
    pub(super) scratch: &'s mut ExprScratch,
    pub(super) tables: &'s mut PreparedParamTables,
    pub(super) arena: &'s mut ChunkArena,
    pub(super) dialect: &'s dyn Dialect,
    pub(super) simd: &'s SimdTable,
    pub(super) intern_views: bool,
}

/// Read-only inputs shared by every instruction of one evaluation.
pub(super) struct Env<'a, 'v> {
    pub(super) view: &'a EvalView<'v>,
    pub(super) active: Option<&'a [u64]>,
    pub(super) params: Args<'a>,
    pub(super) dialect: &'a dyn Dialect,
    pub(super) simd: &'a SimdTable,
    pub(super) intern_views: bool,
}

// vertexia: by-value evaluation (hash join keys, blocking sink columns) builds fresh scratch on
// every call, so it allocates per chunk; pool one ExprScratch per expression in the sink or join
// state, as FilterScratch.pool does for Filter and Project.
/// Evaluate `expr` over `view` into a fresh column, with scratch that lives only for the call.
///
/// Only the by-value wrappers use it; the instructions of a pooled evaluation reach the
/// persistent scratch of their sub-expressions through [`eval_child`].
#[allow(clippy::too_many_arguments)]
pub(super) fn eval_nested(
    expr: &ExprCode,
    view: &EvalView<'_>,
    params: Args<'_>,
    dialect: &dyn Dialect,
    simd: &SimdTable,
    arena: &mut ChunkArena,
    intern_views: bool,
    tables: &mut PreparedParamTables,
) -> Result<ColumnVector> {
    let mut scratch = ExprScratch::default();
    let mut out = placeholder();
    eval_core(
        expr,
        view,
        params,
        &mut EvalCtx {
            scratch: &mut scratch,
            tables,
            arena,
            dialect,
            simd,
            intern_views,
        },
        &mut out,
    )?;
    Ok(out)
}

/// Evaluate sub-expression `expr` over `view` with its own pooled `child` scratch; the column it
/// produces stays in `child.result` until the next call on the same scratch.
pub(super) fn eval_child(
    child: &mut ExprScratch,
    expr: &ExprCode,
    view: &EvalView<'_>,
    env: &Env<'_, '_>,
    arena: &mut ChunkArena,
    tables: &mut PreparedParamTables,
) -> Result<()> {
    let mut out = core::mem::replace(&mut child.result, placeholder());
    let res = eval_core(
        expr,
        view,
        env.params,
        &mut EvalCtx {
            scratch: &mut *child,
            tables,
            arena,
            dialect: env.dialect,
            simd: env.simd,
            intern_views: env.intern_views,
        },
        &mut out,
    );
    child.result = out;
    res
}

/// Destination register of a computing instruction.
fn dst_of(inst: &RegInst) -> RegId {
    match inst {
        RegInst::LoadCol { dst, .. }
        | RegInst::LoadParam { dst, .. }
        | RegInst::LoadNull { dst, .. }
        | RegInst::FusedColCmpParam { dst, .. }
        | RegInst::FusedColCmpCol { dst, .. }
        | RegInst::Binary { dst, .. }
        | RegInst::Unary { dst, .. }
        | RegInst::CallDialect { dst, .. }
        | RegInst::InList { dst, .. }
        | RegInst::Like { dst, .. }
        | RegInst::Case { dst, .. }
        | RegInst::LogicLazy { dst, .. }
        | RegInst::JsonContainedIn { dst, .. }
        | RegInst::ListAgg { dst, .. }
        | RegInst::Cast { dst, .. }
        | RegInst::JsonPath { dst, .. }
        | RegInst::JsonHasKey { dst, .. }
        | RegInst::JsonContains { dst, .. }
        | RegInst::ListPred { dst, .. }
        | RegInst::Distance { dst, .. }
        | RegInst::TupleCmp { dst, .. }
        | RegInst::TimeBucket { dst, .. } => *dst,
    }
}

/// Registers an instruction reads as whole columns (`Binary` reads arguments in place).
fn vector_sources(inst: &RegInst, mut f: impl FnMut(RegId)) {
    match inst {
        RegInst::Unary { src, .. }
        | RegInst::InList { src, .. }
        | RegInst::Like { src, .. }
        | RegInst::Cast { src, .. }
        | RegInst::JsonPath { src, .. }
        | RegInst::JsonHasKey { src, .. }
        | RegInst::JsonContains { src, .. }
        | RegInst::JsonContainedIn { src, .. }
        | RegInst::ListAgg { src, .. }
        | RegInst::ListPred { src, .. }
        | RegInst::TimeBucket { src, .. } => f(*src),
        RegInst::LogicLazy { left, .. } => f(*left),
        RegInst::Distance { left, right, .. } => {
            f(*left);
            f(*right);
        }
        RegInst::TupleCmp { left, right, .. } => left.iter().chain(right).for_each(|r| f(*r)),
        RegInst::CallDialect { args, .. } => args.iter().for_each(|r| f(*r)),
        _ => {}
    }
}

/// Evaluate `expr` over `view` into `out`.
pub(super) fn eval_core(
    expr: &ExprCode,
    view: &EvalView<'_>,
    params: Args<'_>,
    ctx: &mut EvalCtx<'_>,
    out: &mut ColumnVector,
) -> Result<()> {
    let row_count = view.row_count;
    let EvalCtx {
        scratch,
        tables,
        arena,
        dialect,
        simd,
        intern_views,
    } = ctx;
    scratch.fit(expr, row_count);
    let ExprScratch {
        regs,
        kinds,
        active,
        prim,
        children,
        bufs,
        ..
    } = &mut **scratch;
    let mut next_child = 0;
    let active_bmp = prepare_active_bitmap(view.selection, row_count, active);
    let env = Env {
        view,
        active: active_bmp,
        params,
        dialect: *dialect,
        simd,
        intern_views: *intern_views,
    };

    for inst in &expr.insts {
        match inst {
            RegInst::LoadCol { dst, col } => kinds[dst.0 as usize] = RegKind::Col(*col),
            RegInst::LoadParam { dst, param } => kinds[dst.0 as usize] = RegKind::Param(*param),
            _ => {
                // An argument read as a whole column is broadcast into its own pooled register.
                let mut broadcast = Ok(());
                vector_sources(inst, |r| {
                    let i = r.0 as usize;
                    if broadcast.is_ok()
                        && let RegKind::Param(p) = kinds[i]
                    {
                        broadcast = broadcast_into(
                            &params.scalar(p as usize),
                            &expr.reg_types[i],
                            row_count,
                            &mut regs[i],
                            arena,
                        );
                        kinds[i] = RegKind::Reg;
                    }
                });
                broadcast?;
                // The destination leaves the pool while the sources are read (single assignment).
                let d = dst_of(inst).0 as usize;
                let mut dst_col = core::mem::replace(&mut regs[d], placeholder());
                let n_children = nested_count(inst);
                // Pooled programs are sized up front; a single-row or by-value call grows here.
                if children.len() < next_child + n_children {
                    children.resize_with(next_child + n_children, ExprScratch::default);
                }
                let Some(own_children) = children.get_mut(next_child..next_child + n_children)
                else {
                    return Err(SagaxError::Execution(
                        "a nested expression has no scratch".to_owned(),
                    ));
                };
                next_child += n_children;
                let res = {
                    let rf = RegFile {
                        pool: regs,
                        kinds,
                        cols: view.columns,
                        params,
                        types: &expr.reg_types,
                    };
                    exec_inst(
                        inst,
                        expr,
                        &rf,
                        &env,
                        arena,
                        tables,
                        (own_children, bufs),
                        prim,
                        &mut dst_col,
                    )
                };
                regs[d] = dst_col;
                res?;
            }
        }
    }

    let res = expr.result_reg.0 as usize;
    match kinds[res] {
        RegKind::Reg => {
            if regs[res].data_type == out.data_type {
                core::mem::swap(out, &mut regs[res]);
            } else {
                *out = core::mem::replace(&mut regs[res], placeholder());
            }
        }
        RegKind::Col(c) => copy_column_into(
            &view.columns[c as usize],
            out,
            intern_views.then_some(&mut **arena),
        )?,
        RegKind::Param(p) => broadcast_into(
            &params.scalar(p as usize),
            &expr.reg_types[res],
            row_count,
            out,
            arena,
        )?,
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn exec_inst(
    inst: &RegInst,
    expr: &ExprCode,
    rf: &RegFile<'_>,
    env: &Env<'_, '_>,
    scratch_arena: &mut ChunkArena,
    tables: &mut PreparedParamTables,
    nest: (&mut [ExprScratch], &mut NestBufs),
    bufs: &mut PrimBufs,
    out_col: &mut ColumnVector,
) -> Result<()> {
    let view = env.view;
    let row_count = view.row_count;
    let active_bmp = env.active;
    let params = env.params;
    let dialect = env.dialect;
    let simd = env.simd;
    match inst {
        RegInst::LoadNull { ty, .. } => {
            begin(out_col, ty);
            out_col.pad_nulls_to(row_count);
        }
        RegInst::FusedColCmpParam { col, op, param, .. } => eval_fused_col_cmp_param(
            &view.columns[*col as usize],
            *op,
            params.arg(*param as usize),
            view,
            active_bmp,
            dialect,
            simd,
            scratch_arena,
            bufs,
            out_col,
        )?,
        RegInst::FusedColCmpCol {
            left_col,
            op,
            right_col,
            ..
        } => eval_binary_into(
            super::pool::Operand::Col(&view.columns[*left_col as usize]),
            *op,
            super::pool::Operand::Col(&view.columns[*right_col as usize]),
            view,
            active_bmp,
            dialect,
            simd,
            scratch_arena,
            bufs,
            out_col,
        )?,
        RegInst::Binary {
            op, left, right, ..
        } => eval_binary_into(
            rf.operand(*left),
            *op,
            rf.operand(*right),
            view,
            active_bmp,
            dialect,
            simd,
            scratch_arena,
            bufs,
            out_col,
        )?,
        RegInst::Unary { dst, op, src } => {
            let s = rf.col(*src);
            let out_ty = expr.reg_types[dst.0 as usize].clone();
            if prims::unary(
                *op,
                s,
                row_count,
                view.selection,
                active_bmp,
                simd,
                bufs,
                out_col,
            )? {
                return Ok(());
            }
            begin(out_col, &out_ty);
            let out = &mut *out_col;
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
        }
        RegInst::InList {
            dst: _,
            src,
            list_param,
        } => {
            let s = rf.col(*src);
            let list_val = params.value(*list_param as usize);
            let items = super::prepared::list_items(&list_val);
            // Built on the first live row; later rows find it by slot.
            if !view.selection.is_empty() {
                let (tbl, _) = tables.in_list(*list_param, &list_val, dialect)?;
                if let Some(t) = tbl.probe_table(&s.data)
                    && prims::in_probe(
                        t,
                        tbl.has_null(),
                        s,
                        row_count,
                        view.selection,
                        simd,
                        bufs,
                        out_col,
                    )?
                {
                    return Ok(());
                }
            }
            begin(out_col, &DataType::Bool);
            let out = &mut *out_col;
            for row in 0..row_count {
                if !is_row_active(active_bmp, row_count, row) || !s.validity.is_valid(row) {
                    out.push_null();
                    continue;
                }
                let (tbl, probe) = tables.in_list(*list_param, &list_val, dialect)?;
                // SAFETY: the column's backing pages and arena outlive this evaluation.
                match unsafe { tbl.contains_row(items, s, row, probe, dialect) } {
                    Some(hit) => out.push_scalar(&ScalarValue::Bool(hit), scratch_arena)?,
                    None => out.push_null(),
                }
            }
        }
        RegInst::Like {
            dst: _,
            src,
            pattern_param,
            case_insensitive,
        } => {
            let s = rf.col(*src);
            let pat = params.value(*pattern_param as usize);
            if matches!(pat, ParamValue::Null) && matches!(s.data, ColumnData::String(_)) {
                begin(out_col, &DataType::Bool);
                out_col.pad_nulls_to(row_count);
                return Ok(());
            }
            if let ParamValue::String(pattern) = pat {
                // The pattern compiles once per slot; the matcher then runs over the column.
                let shape = tables.like_shape(*pattern_param, pattern, *case_insensitive);
                if prims::like(
                    s,
                    shape.0,
                    shape.1,
                    row_count,
                    view.selection,
                    simd,
                    bufs,
                    out_col,
                )? {
                    return Ok(());
                }
            }
            begin(out_col, &DataType::Bool);
            let out = &mut *out_col;
            for row in 0..row_count {
                if !is_row_active(active_bmp, row_count, row) {
                    out.push_null();
                    continue;
                }
                match (&s.data, s.validity.is_valid(row)) {
                    (ColumnData::String(v), true) if row < v.len() => {
                        let ParamValue::String(pattern) = pat else {
                            if matches!(pat, ParamValue::Null) {
                                out.push_null();
                                continue;
                            }
                            return Err(SagaxError::Execution(format!(
                                "Like pattern {pat:?} is not String"
                            )));
                        };
                        // SAFETY: the column's backing pages and arena outlive this evaluation.
                        let bytes = unsafe { v[row].as_bytes() };
                        let text = String::from_utf8_lossy(bytes);
                        let hit =
                            tables.like_matches(*pattern_param, pattern, *case_insensitive, &text);
                        out.push_scalar(&ScalarValue::Bool(hit), scratch_arena)?;
                    }
                    _ => match unsafe { s.get_scalar(row) } {
                        ScalarValue::Null => out.push_null(),
                        other => return Err(SagaxError::Execution(format!("Like on {other:?}"))),
                    },
                }
            }
        }
        RegInst::Cast {
            dst: _,
            src,
            target,
        } => {
            let s = rf.col(*src);
            if matches!(target, DataType::Float64)
                && prims::cast_int_to_float(s, row_count, view.selection, simd, bufs, out_col)?
            {
                return Ok(());
            }
            begin(out_col, target);
            let out = &mut *out_col;
            for row in 0..row_count {
                if !is_row_active(active_bmp, row_count, row) {
                    out.push_null();
                    continue;
                }
                let sv = unsafe { s.get_scalar(row) };
                let cv = cast_value(&sv, target)?;
                out.push_scalar(&cv, scratch_arena)?;
            }
        }
        RegInst::JsonPath { dst: _, src, path } => {
            let s = rf.col(*src);
            begin(out_col, &DataType::Json);
            let out = &mut *out_col;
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
        }
        RegInst::JsonHasKey {
            dst: _,
            src,
            key_param,
        } => {
            let s = rf.col(*src);
            let kp = params.value(*key_param as usize);
            begin(out_col, &DataType::Bool);
            let out = &mut *out_col;
            for row in 0..row_count {
                if !is_row_active(active_bmp, row_count, row) {
                    out.push_null();
                    continue;
                }
                match (unsafe { s.get_scalar(row) }, kp) {
                    (ScalarValue::Null, _) | (_, ParamValue::Null) => out.push_null(),
                    (ScalarValue::Json(j), ParamValue::String(k)) => {
                        out.push_scalar(&ScalarValue::Bool(j.has_key(k)), scratch_arena)?;
                    }
                    (other, _) => {
                        return Err(SagaxError::Execution(format!("JsonHasKey on {other:?}")));
                    }
                }
            }
        }
        RegInst::JsonContains {
            dst: _,
            src,
            needle_param,
        } => {
            let s = rf.col(*src);
            let np = params.value(*needle_param as usize);
            begin(out_col, &DataType::Bool);
            let out = &mut *out_col;
            for row in 0..row_count {
                if !is_row_active(active_bmp, row_count, row) {
                    out.push_null();
                    continue;
                }
                match (unsafe { s.get_scalar(row) }, np) {
                    (ScalarValue::Null, _) | (_, ParamValue::Null) => out.push_null(),
                    (ScalarValue::Json(j), ParamValue::Json(n)) => {
                        out.push_scalar(&ScalarValue::Bool(j.contains(n)), scratch_arena)?;
                    }
                    (other, _) => {
                        return Err(SagaxError::Execution(format!("JsonContains on {other:?}")));
                    }
                }
            }
        }
        RegInst::JsonContainedIn {
            dst: _,
            src,
            container_param,
        } => {
            let s = rf.col(*src);
            let cp = params.value(*container_param as usize);
            begin(out_col, &DataType::Bool);
            let out = &mut *out_col;
            for row in 0..row_count {
                if !is_row_active(active_bmp, row_count, row) {
                    out.push_null();
                    continue;
                }
                match (unsafe { s.get_scalar(row) }, cp) {
                    (ScalarValue::Null, _) | (_, ParamValue::Null) => out.push_null(),
                    (ScalarValue::Json(j), ParamValue::Json(c)) => {
                        out.push_scalar(&ScalarValue::Bool(c.contains(&j)), scratch_arena)?;
                    }
                    (other, _) => {
                        return Err(SagaxError::Execution(format!(
                            "JsonContainedIn on {other:?}"
                        )));
                    }
                }
            }
        }
        other => eval_extended_inst(other, expr, rf, env, scratch_arena, tables, nest, out_col)?,
    }
    Ok(())
}
