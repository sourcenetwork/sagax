//! Vectorized register-bytecode interpreter and adaptive filter evaluation.

use sagax_core::{DataType, Dialect, Result, SagaxError, ScalarValue};
use sagax_data::vector::ColumnData;
use sagax_data::{ChunkArena, ColumnVector, DataChunk, SelectionMode, SelectionVector};
use sagax_plan::reference::{cast_value, eval_agg_values, eval_distance, like_match};
use sagax_plan::{BinaryOp, DistanceMetric, TimeUnit, UnaryOp};
use sagax_simd::SimdTable;

use crate::bytecode::{ExprCode, RegInst};
use crate::state::PipelineState;

mod helpers;
pub use helpers::eval_expr_into_arena;
use helpers::{
    EvalView, clone_reintern_views, eval_binary_vectors, eval_fused_col_cmp_param, is_active_row,
    try_eval_fused_filter_in_place, try_eval_native_multi_filter,
};

/// Evaluate `predicates` conjunctively against `chunk`, updating `chunk.selection` in place.
///
/// Reorders predicates within contiguous non-fallible segments using observed drop counts
/// so the most selective cheap predicate runs first without ever reordering across a
/// fallible expression.
pub fn eval_filter_stage(
    op_index: u16,
    predicates: &[ExprCode],
    chunk: &mut DataChunk,
    params: &[ScalarValue],
    dialect: &dyn Dialect,
    simd: &SimdTable,
    state: &mut PipelineState,
) -> Result<()> {
    let rows_in = chunk.active_len();
    if rows_in == 0 || predicates.is_empty() {
        state.record_op(op_index, rows_in, rows_in);
        return Ok(());
    }

    // Native Cranelift short-circuiting filter kernel fast path.
    if try_eval_native_multi_filter(op_index, predicates, chunk, params, &state.native) {
        let rows_out = chunk.active_len();
        state.record_op(op_index, rows_in, rows_out);
        return Ok(());
    }

    // Initialize adaptive predicate order and drop counters once per Filter operator.
    {
        let ord = &mut state.filter_orders[op_index as usize];
        if ord.len() != predicates.len() {
            *ord = (0..predicates.len()).collect();
            state.filter_drops[op_index as usize] = vec![0; predicates.len()];
        }
    }

    let pred_count = state.filter_orders[op_index as usize].len();
    for pos in 0..pred_count {
        if chunk.selection.is_empty() {
            break;
        }
        let pred_idx = state.filter_orders[op_index as usize][pos];
        let before = chunk.selection.len();
        let pred = &predicates[pred_idx];

        let fast_handled =
            if let [RegInst::FusedColCmpParam { col, op, param, .. }] = pred.insts.as_slice() {
                try_eval_fused_filter_in_place(
                    &chunk.columns[*col as usize],
                    *op,
                    &params[*param as usize],
                    &mut chunk.selection,
                    simd,
                )
            } else {
                false
            };

        if !fast_handled {
            let res_vec = eval_expr_chunk(pred, chunk, params, dialect, simd)?;
            let ColumnData::Bool(bools) = &res_vec.data else {
                return Err(SagaxError::Execution(
                    "filter predicate did not produce Bool column".to_owned(),
                ));
            };
            let use_bitmap = state.knobs.selection_mode == SelectionMode::Bitmap
                && chunk.selection.is_flat()
                && (before as f64 / chunk.row_count.max(1) as f64) >= state.knobs.bitmap_threshold;

            if use_bitmap {
                let words = chunk.row_count.div_ceil(64);
                let mut mask = vec![0u64; words];
                for i in 0..chunk.row_count {
                    if res_vec.validity.is_valid(i) && bools[i] != 0 {
                        mask[i / 64] |= 1u64 << (i % 64);
                    }
                }
                let mut surviving = Vec::with_capacity(before);
                for (w_idx, &word) in mask.iter().enumerate() {
                    let mut w = word;
                    while w != 0 {
                        let bit = w.trailing_zeros() as usize;
                        let r = w_idx * 64 + bit;
                        if r < chunk.row_count {
                            surviving.push(r as u16);
                        }
                        w &= w - 1;
                    }
                }
                chunk.selection.set_indices(&surviving);
            } else {
                chunk
                    .selection
                    .filter_in_place(|row| res_vec.validity.is_valid(row) && bools[row] != 0);
            }
        }

        let after = chunk.selection.len();
        let dropped = (before - after) as u64;
        if let Some(d) = state.filter_drops[op_index as usize].get_mut(pred_idx) {
            *d += dropped;
        }
    }

    // Reorder within each contiguous run of non-fallible predicates by descending drop rate.
    let drops = &state.filter_drops[op_index as usize];
    let ord = &mut state.filter_orders[op_index as usize];
    let mut start = 0usize;
    while start < ord.len() {
        if predicates[ord[start]].fallible {
            start += 1;
            continue;
        }
        let mut end = start + 1;
        while end < ord.len() && !predicates[ord[end]].fallible {
            end += 1;
        }
        ord[start..end].sort_by(|&a, &b| {
            let cost_a = predicates[a].cost as u8;
            let cost_b = predicates[b].cost as u8;
            drops[b].cmp(&drops[a]).then_with(|| cost_a.cmp(&cost_b))
        });
        start = end;
    }

    let rows_out = chunk.active_len();
    state.record_op(op_index, rows_in, rows_out);
    Ok(())
}

/// Evaluate a compiled [`ExprCode`] over all rows in `chunk` (active rows only when sparse),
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
///
/// When `copy_loaded_views` is `true`, long [`sagax_data::StringView`]s loaded from `chunk`
/// are also copied into `scratch_arena` so the returned vector outlives `chunk.arena`.
pub fn eval_expr_chunk_in_arena(
    expr: &ExprCode,
    chunk: &DataChunk,
    params: &[ScalarValue],
    dialect: &dyn Dialect,
    simd: &SimdTable,
    scratch_arena: &mut ChunkArena,
    copy_loaded_views: bool,
) -> Result<ColumnVector> {
    eval_expr_view_in_arena(
        expr,
        &EvalView::from_chunk(chunk),
        params,
        dialect,
        simd,
        scratch_arena,
        copy_loaded_views,
    )
}

fn eval_expr_view_in_arena(
    expr: &ExprCode,
    view: &EvalView<'_>,
    params: &[ScalarValue],
    dialect: &dyn Dialect,
    simd: &SimdTable,
    scratch_arena: &mut ChunkArena,
    copy_loaded_views: bool,
) -> Result<ColumnVector> {
    let row_count = view.row_count;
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
                let vec = eval_fused_col_cmp_param(
                    &view.columns[*col as usize],
                    *op,
                    &params[*param as usize],
                    view,
                    simd,
                )?;
                regs[dst.0 as usize] = vec;
            }
            RegInst::FusedColCmpCol {
                dst,
                left_col,
                op,
                right_col,
            } => {
                let vec = eval_binary_vectors(
                    &view.columns[*left_col as usize],
                    *op,
                    &view.columns[*right_col as usize],
                    view,
                    dialect,
                    simd,
                    scratch_arena,
                )?;
                regs[dst.0 as usize] = vec;
            }
            RegInst::Binary {
                dst,
                op,
                left,
                right,
            } => {
                let vec = eval_binary_vectors(
                    &regs[left.0 as usize],
                    *op,
                    &regs[right.0 as usize],
                    view,
                    dialect,
                    simd,
                    scratch_arena,
                )?;
                regs[dst.0 as usize] = vec;
            }
            RegInst::Unary { dst, op, src } => {
                let s = &regs[src.0 as usize];
                let out_ty = expr.reg_types[dst.0 as usize].clone();
                let mut out = ColumnVector::with_capacity(out_ty, row_count);
                for row in 0..row_count {
                    if !is_active_row(view.selection, row) {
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
            RegInst::CallDialect {
                dst,
                func,
                args,
                ret_type,
                ..
            } => {
                let mut out = ColumnVector::with_capacity(ret_type.clone(), row_count);
                let mut arg_buf = Vec::with_capacity(args.len());
                for row in 0..row_count {
                    if !is_active_row(view.selection, row) {
                        out.push_null();
                        continue;
                    }
                    arg_buf.clear();
                    for ar in args {
                        arg_buf.push(unsafe { regs[ar.0 as usize].get_scalar(row) });
                    }
                    let val = dialect.eval_scalar(*func, &arg_buf)?;
                    out.push_scalar(&val, scratch_arena)?;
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
                    if !is_active_row(view.selection, row) {
                        out.push_null();
                        continue;
                    }
                    let sv = unsafe { s.get_scalar(row) };
                    if sv.is_null() {
                        out.push_null();
                        continue;
                    }
                    match list_val {
                        ScalarValue::Null => out.push_null(),
                        ScalarValue::List(items) => {
                            let mut saw_null = false;
                            let mut matched = false;
                            for item in items {
                                if item.is_null() {
                                    saw_null = true;
                                } else if dialect.equals(&sv, item, true) == Some(true) {
                                    matched = true;
                                    break;
                                }
                            }
                            if matched {
                                out.push_scalar(&ScalarValue::Bool(true), scratch_arena)?;
                            } else if saw_null {
                                out.push_null();
                            } else {
                                out.push_scalar(&ScalarValue::Bool(false), scratch_arena)?;
                            }
                        }
                        other => {
                            return Err(SagaxError::Execution(format!(
                                "InList param not list: {other:?}"
                            )));
                        }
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
                    if !is_active_row(view.selection, row) {
                        out.push_null();
                        continue;
                    }
                    let sv = unsafe { s.get_scalar(row) };
                    match (&sv, pat) {
                        (ScalarValue::Null, _) | (_, ScalarValue::Null) => out.push_null(),
                        (ScalarValue::String(text), ScalarValue::String(p)) => {
                            out.push_scalar(
                                &ScalarValue::Bool(like_match(text, p, *case_insensitive)),
                                scratch_arena,
                            )?;
                        }
                        (other, _) => {
                            return Err(SagaxError::Execution(format!("Like on {other:?}")));
                        }
                    }
                }
                regs[dst.0 as usize] = out;
            }
            RegInst::Case {
                dst,
                arms,
                else_expr,
                ret_type,
            } => {
                let mut cond_vecs = Vec::with_capacity(arms.len());
                for (w, _) in arms {
                    cond_vecs.push(eval_expr_view_in_arena(
                        w,
                        view,
                        params,
                        dialect,
                        simd,
                        scratch_arena,
                        copy_loaded_views,
                    )?);
                }
                let mut undecided: Vec<u16> = (0..row_count)
                    .filter(|&r| is_active_row(view.selection, r))
                    .map(|r| r as u16)
                    .collect();
                let mut val_vecs = Vec::with_capacity(arms.len());
                let mut taken_arm = vec![None::<usize>; row_count];
                for (arm_idx, (_, t)) in arms.iter().enumerate() {
                    let mut arm_rows = Vec::new();
                    let mut still = Vec::new();
                    for &r in &undecided {
                        let wv = unsafe { cond_vecs[arm_idx].get_scalar(r as usize) };
                        if matches!(wv, ScalarValue::Bool(true)) {
                            taken_arm[r as usize] = Some(arm_idx);
                            arm_rows.push(r);
                        } else {
                            still.push(r);
                        }
                    }
                    undecided = still;
                    if arm_rows.is_empty() {
                        val_vecs.push(None);
                    } else {
                        let mut arm_sel = SelectionVector::new_flat(row_count);
                        arm_sel.set_indices(&arm_rows);
                        val_vecs.push(Some(eval_expr_view_in_arena(
                            t,
                            &view.with_selection(&arm_sel),
                            params,
                            dialect,
                            simd,
                            scratch_arena,
                            copy_loaded_views,
                        )?));
                    }
                }
                let else_vec = if undecided.is_empty() {
                    None
                } else {
                    let mut else_sel = SelectionVector::new_flat(row_count);
                    else_sel.set_indices(&undecided);
                    Some(eval_expr_view_in_arena(
                        else_expr,
                        &view.with_selection(&else_sel),
                        params,
                        dialect,
                        simd,
                        scratch_arena,
                        copy_loaded_views,
                    )?)
                };
                let mut out = ColumnVector::with_capacity(ret_type.clone(), row_count);
                for (row, arm_opt) in taken_arm.iter().enumerate().take(row_count) {
                    if !is_active_row(view.selection, row) {
                        out.push_null();
                        continue;
                    }
                    let val = if let Some(arm_idx) = arm_opt {
                        unsafe {
                            val_vecs[*arm_idx]
                                .as_ref()
                                .unwrap_unchecked()
                                .get_scalar(row)
                        }
                    } else if let Some(ev) = &else_vec {
                        unsafe { ev.get_scalar(row) }
                    } else {
                        ScalarValue::Null
                    };
                    out.push_scalar(&val, scratch_arena)?;
                }
                regs[dst.0 as usize] = out;
            }
            RegInst::LogicLazy {
                dst,
                is_and,
                left,
                right,
            } => {
                let l = &regs[left.0 as usize];
                let mut need_rhs = Vec::new();
                for row in 0..row_count {
                    if !is_active_row(view.selection, row) {
                        continue;
                    }
                    let lv = unsafe { l.get_scalar(row) };
                    let short = (*is_and && matches!(lv, ScalarValue::Bool(false)))
                        || (!*is_and && matches!(lv, ScalarValue::Bool(true)));
                    if !short {
                        need_rhs.push(row as u16);
                    }
                }
                let r_vec = if need_rhs.is_empty() {
                    None
                } else {
                    let mut sub_sel = SelectionVector::new_flat(row_count);
                    sub_sel.set_indices(&need_rhs);
                    Some(eval_expr_view_in_arena(
                        right,
                        &view.with_selection(&sub_sel),
                        params,
                        dialect,
                        simd,
                        scratch_arena,
                        copy_loaded_views,
                    )?)
                };
                let mut out = ColumnVector::with_capacity(DataType::Bool, row_count);
                for row in 0..row_count {
                    if !is_active_row(view.selection, row) {
                        out.push_null();
                        continue;
                    }
                    let lv = unsafe { l.get_scalar(row) };
                    if *is_and {
                        if matches!(lv, ScalarValue::Bool(false)) {
                            out.push_scalar(&ScalarValue::Bool(false), scratch_arena)?;
                        } else {
                            let rv = r_vec
                                .as_ref()
                                .map_or(ScalarValue::Null, |v| unsafe { v.get_scalar(row) });
                            if matches!(rv, ScalarValue::Bool(false)) {
                                out.push_scalar(&ScalarValue::Bool(false), scratch_arena)?;
                            } else if matches!(lv, ScalarValue::Bool(true))
                                && matches!(rv, ScalarValue::Bool(true))
                            {
                                out.push_scalar(&ScalarValue::Bool(true), scratch_arena)?;
                            } else {
                                out.push_null();
                            }
                        }
                    } else if matches!(lv, ScalarValue::Bool(true)) {
                        out.push_scalar(&ScalarValue::Bool(true), scratch_arena)?;
                    } else {
                        let rv = r_vec
                            .as_ref()
                            .map_or(ScalarValue::Null, |v| unsafe { v.get_scalar(row) });
                        if matches!(rv, ScalarValue::Bool(true)) {
                            out.push_scalar(&ScalarValue::Bool(true), scratch_arena)?;
                        } else if matches!(lv, ScalarValue::Bool(false))
                            && matches!(rv, ScalarValue::Bool(false))
                        {
                            out.push_scalar(&ScalarValue::Bool(false), scratch_arena)?;
                        } else {
                            out.push_null();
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
                    if !is_active_row(view.selection, row) {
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
            RegInst::ListAgg {
                dst,
                src,
                kind,
                inner_col,
            } => {
                let s = &regs[src.0 as usize];
                let out_ty = expr.reg_types[dst.0 as usize].clone();
                let mut out = ColumnVector::with_capacity(out_ty, row_count);
                for row in 0..row_count {
                    if !is_active_row(view.selection, row) {
                        out.push_null();
                        continue;
                    }
                    match unsafe { s.get_scalar(row) } {
                        ScalarValue::Null => out.push_null(),
                        ScalarValue::List(items) => {
                            let mut vals = Vec::new();
                            for item in items {
                                let v = match inner_col {
                                    Some(col) => match item {
                                        ScalarValue::List(fields) => fields
                                            .get(*col as usize)
                                            .cloned()
                                            .unwrap_or(ScalarValue::Null),
                                        ScalarValue::Null => ScalarValue::Null,
                                        other => {
                                            return Err(SagaxError::Execution(format!(
                                                "ListAgg inner_col expected tuple row, got {other:?}"
                                            )));
                                        }
                                    },
                                    None => item,
                                };
                                if !v.is_null() {
                                    vals.push(v);
                                }
                            }
                            let val = eval_agg_values(*kind, dialect, vals)?;
                            out.push_scalar(&val, scratch_arena)?;
                        }
                        other => {
                            return Err(SagaxError::Execution(format!("ListAgg on {other:?}")));
                        }
                    }
                }
                regs[dst.0 as usize] = out;
            }
            RegInst::Cast { dst, src, target } => {
                let s = &regs[src.0 as usize];
                let mut out = ColumnVector::with_capacity(target.clone(), row_count);
                for row in 0..row_count {
                    if !is_active_row(view.selection, row) {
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
                    if !is_active_row(view.selection, row) {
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
                    if !is_active_row(view.selection, row) {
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
                    if !is_active_row(view.selection, row) {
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
            RegInst::ListPred {
                dst,
                kind,
                src,
                item_expr,
            } => {
                let s = &regs[src.0 as usize];
                let mut out = ColumnVector::with_capacity(DataType::Bool, row_count);
                for row in 0..row_count {
                    if !is_active_row(view.selection, row) {
                        out.push_null();
                        continue;
                    }
                    match unsafe { s.get_scalar(row) } {
                        ScalarValue::Null => out.push_null(),
                        ScalarValue::List(items) => {
                            let elem_ty = match &s.data_type {
                                DataType::List(inner) => (**inner).clone(),
                                _ => DataType::Null,
                            };
                            let mut sub_chunk =
                                DataChunk::with_schema(&[elem_ty], items.len().max(1));
                            for item in &items {
                                sub_chunk.columns[0].push_scalar(item, &mut sub_chunk.arena)?;
                            }
                            sub_chunk.row_count = items.len();
                            sub_chunk.selection.reset_flat(items.len());
                            let pred_res = eval_expr_chunk_in_arena(
                                item_expr,
                                &sub_chunk,
                                params,
                                dialect,
                                simd,
                                scratch_arena,
                                false,
                            )?;
                            let mut any_true = false;
                            let mut all_true = true;
                            for i in 0..items.len() {
                                let pv = unsafe { pred_res.get_scalar(i) };
                                match pv {
                                    ScalarValue::Bool(true) => any_true = true,
                                    ScalarValue::Bool(false) | ScalarValue::Null => {
                                        all_true = false
                                    }
                                    other => {
                                        return Err(SagaxError::Execution(format!(
                                            "ListPred arm returned {other:?}"
                                        )));
                                    }
                                }
                            }
                            let b = match kind {
                                0 => any_true,
                                1 => all_true,
                                _ => !any_true,
                            };
                            out.push_scalar(&ScalarValue::Bool(b), scratch_arena)?;
                        }
                        other => {
                            return Err(SagaxError::Execution(format!("ListPred on {other:?}")));
                        }
                    }
                }
                regs[dst.0 as usize] = out;
            }
            RegInst::Distance {
                dst,
                metric,
                left,
                right,
            } => {
                let l = &regs[left.0 as usize];
                let r = &regs[right.0 as usize];
                let mut out = ColumnVector::with_capacity(DataType::Float64, row_count);
                match (&l.data, &r.data) {
                    (
                        ColumnData::FixedVector { dim: dl, data: la },
                        ColumnData::FixedVector { dim: dr, data: rb },
                    ) if dl == dr => {
                        let d = *dl as usize;
                        for row in 0..row_count {
                            if !is_active_row(view.selection, row)
                                || !l.validity.is_valid(row)
                                || !r.validity.is_valid(row)
                            {
                                out.push_null();
                                continue;
                            }
                            let va = &la[row * d..(row + 1) * d];
                            let vb = &rb[row * d..(row + 1) * d];
                            let dist = match metric {
                                DistanceMetric::Dot => (simd.dot_f32)(va, vb),
                                DistanceMetric::Euclidean => (simd.euclidean_f32)(va, vb),
                                DistanceMetric::Cosine => (simd.cosine_f32)(va, vb),
                            };
                            out.push_scalar(&ScalarValue::Float64(dist), scratch_arena)?;
                        }
                    }
                    _ => {
                        for row in 0..row_count {
                            if !is_active_row(view.selection, row) {
                                out.push_null();
                                continue;
                            }
                            let lv = unsafe { l.get_scalar(row) };
                            let rv = unsafe { r.get_scalar(row) };
                            match (lv, rv) {
                                (ScalarValue::Null, _) | (_, ScalarValue::Null) => out.push_null(),
                                (ScalarValue::FixedVector(a), ScalarValue::FixedVector(b)) => {
                                    out.push_scalar(
                                        &ScalarValue::Float64(eval_distance(*metric, &a, &b)),
                                        scratch_arena,
                                    )?;
                                }
                                _ => {
                                    return Err(SagaxError::Execution(
                                        "Distance invalid operands".to_owned(),
                                    ));
                                }
                            }
                        }
                    }
                }
                regs[dst.0 as usize] = out;
            }
            RegInst::TupleCmp {
                dst,
                op,
                left,
                right,
                orders,
            } => {
                let mut out = ColumnVector::with_capacity(DataType::Bool, row_count);
                for row in 0..row_count {
                    if !is_active_row(view.selection, row) {
                        out.push_null();
                        continue;
                    }
                    let mut decided = None;
                    for (i, (lr, rr)) in left.iter().zip(right.iter()).enumerate() {
                        let lv = unsafe { regs[lr.0 as usize].get_scalar(row) };
                        let rv = unsafe { regs[rr.0 as usize].get_scalar(row) };
                        let (dir, nulls) = orders.get(i).copied().unwrap_or((
                            sagax_core::SortDir::Asc,
                            sagax_core::NullOrder::NullsFirst,
                        ));
                        let ord = match (lv.is_null(), rv.is_null()) {
                            (true, true) => core::cmp::Ordering::Equal,
                            (true, false) => match nulls {
                                sagax_core::NullOrder::NullsFirst => core::cmp::Ordering::Less,
                                sagax_core::NullOrder::NullsLast => core::cmp::Ordering::Greater,
                            },
                            (false, true) => match nulls {
                                sagax_core::NullOrder::NullsFirst => core::cmp::Ordering::Greater,
                                sagax_core::NullOrder::NullsLast => core::cmp::Ordering::Less,
                            },
                            (false, false) => {
                                let c = dialect.compare(&lv, &rv);
                                match dir {
                                    sagax_core::SortDir::Asc => c,
                                    sagax_core::SortDir::Desc => c.reverse(),
                                }
                            }
                        };
                        if ord != core::cmp::Ordering::Equal {
                            let hit = match op {
                                BinaryOp::Eq => false,
                                BinaryOp::Ne => true,
                                BinaryOp::Lt | BinaryOp::Le => ord == core::cmp::Ordering::Less,
                                BinaryOp::Gt | BinaryOp::Ge => ord == core::cmp::Ordering::Greater,
                                _ => false,
                            };
                            decided = Some(ScalarValue::Bool(hit));
                            break;
                        }
                    }
                    let final_val = decided.unwrap_or({
                        ScalarValue::Bool(matches!(op, BinaryOp::Eq | BinaryOp::Le | BinaryOp::Ge))
                    });
                    out.push_scalar(&final_val, scratch_arena)?;
                }
                regs[dst.0 as usize] = out;
            }
            RegInst::TimeBucket {
                dst,
                src,
                unit,
                width_param,
            } => {
                let s = &regs[src.0 as usize];
                let w = match params[*width_param as usize] {
                    ScalarValue::Int64(v) if v > 0 => v,
                    _ => {
                        return Err(SagaxError::Execution(
                            "TimeBucket width must be positive Int64".to_owned(),
                        ));
                    }
                };
                let unit_ns: i64 = match unit {
                    TimeUnit::Microsecond => 1_000,
                    TimeUnit::Millisecond => 1_000_000,
                    TimeUnit::Second => 1_000_000_000,
                    TimeUnit::Minute => 60_000_000_000,
                    TimeUnit::Hour => 3_600_000_000_000,
                    TimeUnit::Day => 86_400_000_000_000,
                    TimeUnit::Week => 604_800_000_000_000,
                };
                let step = unit_ns
                    .checked_mul(w)
                    .ok_or_else(|| SagaxError::Execution("TimeBucket width overflow".to_owned()))?;
                let mut out = ColumnVector::with_capacity(DataType::Timestamp, row_count);
                for row in 0..row_count {
                    if !is_active_row(view.selection, row) {
                        out.push_null();
                        continue;
                    }
                    match unsafe { s.get_scalar(row) } {
                        ScalarValue::Null => out.push_null(),
                        ScalarValue::Timestamp(ns) => {
                            let bucket =
                                ns.div_euclid(step).checked_mul(step).ok_or_else(|| {
                                    SagaxError::Execution(
                                        "TimeBucket timestamp overflow".to_owned(),
                                    )
                                })?;
                            out.push_scalar(&ScalarValue::Timestamp(bucket), scratch_arena)?;
                        }
                        other => {
                            return Err(SagaxError::Execution(format!("TimeBucket on {other:?}")));
                        }
                    }
                }
                regs[dst.0 as usize] = out;
            }
        }
    }

    Ok(regs.swap_remove(expr.result_reg.0 as usize))
}
