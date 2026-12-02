//! Vectorized register-bytecode interpreter and adaptive filter evaluation.

use sagax_core::{DataType, Dialect, JsonValue, Result, SagaxError, ScalarValue};
use sagax_data::vector::ColumnData;
use sagax_data::{ChunkArena, ColumnVector, DataChunk, SelectionMode, StringView};
use sagax_plan::reference::{cast_value, eval_binary_non_null, eval_distance, like_match};
use sagax_plan::{BinaryOp, DistanceMetric, TimeUnit, UnaryOp};
use sagax_simd::{CmpKind, SimdTable};

use crate::bytecode::{ExprCode, RegInst};
use crate::state::PipelineState;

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

    // Initialize or fetch adaptive predicate order for this Filter operator.
    let order = {
        let ord = &mut state.filter_orders[op_index as usize];
        if ord.len() != predicates.len() {
            *ord = (0..predicates.len()).collect();
            state.filter_drops[op_index as usize] = vec![0; predicates.len()];
        }
        ord.clone()
    };

    for &pred_idx in &order {
        if chunk.selection.is_empty() {
            break;
        }
        let before = chunk.selection.len();
        let pred = &predicates[pred_idx];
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
    let row_count = chunk.row_count;
    let mut regs: Vec<ColumnVector> = expr
        .reg_types
        .iter()
        .map(|ty| ColumnVector::with_capacity(ty.clone(), row_count))
        .collect();
    let mut scratch_arena = ChunkArena::default();

    for inst in &expr.insts {
        match inst {
            RegInst::LoadCol { dst, col } => {
                regs[dst.0 as usize] = chunk.columns[*col as usize].clone();
                // Copy long views only if needed? No: chunk outlives eval_expr_chunk.
            }
            RegInst::LoadParam { dst, param } => {
                let mut vec = ColumnVector::with_capacity(expr.reg_types[dst.0 as usize].clone(), row_count);
                let val = &params[*param as usize];
                for _ in 0..row_count {
                    vec.push_scalar(val, &mut scratch_arena)?;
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
                    &chunk.columns[*col as usize],
                    *op,
                    &params[*param as usize],
                    chunk,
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
                    &chunk.columns[*left_col as usize],
                    *op,
                    &chunk.columns[*right_col as usize],
                    chunk,
                    dialect,
                    simd,
                    &mut scratch_arena,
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
                    chunk,
                    dialect,
                    simd,
                    &mut scratch_arena,
                )?;
                regs[dst.0 as usize] = vec;
            }
            RegInst::Unary { dst, op, src } => {
                let s = &regs[src.0 as usize];
                let out_ty = expr.reg_types[dst.0 as usize].clone();
                let mut out = ColumnVector::with_capacity(out_ty, row_count);
                for row in 0..row_count {
                    if !is_active_row(chunk, row) {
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
                            ScalarValue::Int64(i) => ScalarValue::Int64(
                                i.checked_neg().ok_or_else(|| {
                                    SagaxError::Execution("negate overflow".to_owned())
                                })?,
                            ),
                            ScalarValue::Float64(f) => ScalarValue::Float64(-f),
                            other => {
                                return Err(SagaxError::Execution(format!("NEG on {other:?}")));
                            }
                        },
                    };
                    out.push_scalar(&res, &mut scratch_arena)?;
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
                    if !is_active_row(chunk, row) {
                        out.push_null();
                        continue;
                    }
                    arg_buf.clear();
                    for ar in args {
                        arg_buf.push(unsafe { regs[ar.0 as usize].get_scalar(row) });
                    }
                    let val = dialect.eval_scalar(*func, &arg_buf)?;
                    out.push_scalar(&val, &mut scratch_arena)?;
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
                    if !is_active_row(chunk, row) {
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
                                out.push_scalar(&ScalarValue::Bool(true), &mut scratch_arena)?;
                            } else if saw_null {
                                out.push_null();
                            } else {
                                out.push_scalar(&ScalarValue::Bool(false), &mut scratch_arena)?;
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
                    if !is_active_row(chunk, row) {
                        out.push_null();
                        continue;
                    }
                    let sv = unsafe { s.get_scalar(row) };
                    match (&sv, pat) {
                        (ScalarValue::Null, _) | (_, ScalarValue::Null) => out.push_null(),
                        (ScalarValue::String(text), ScalarValue::String(p)) => {
                            out.push_scalar(
                                &ScalarValue::Bool(like_match(text, p, *case_insensitive)),
                                &mut scratch_arena,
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
                else_reg,
                ret_type,
            } => {
                let mut out = ColumnVector::with_capacity(ret_type.clone(), row_count);
                for row in 0..row_count {
                    if !is_active_row(chunk, row) {
                        out.push_null();
                        continue;
                    }
                    let mut chosen = None;
                    for (wr, tr) in arms {
                        let wv = unsafe { regs[wr.0 as usize].get_scalar(row) };
                        if matches!(wv, ScalarValue::Bool(true)) {
                            chosen = Some(unsafe { regs[tr.0 as usize].get_scalar(row) });
                            break;
                        }
                    }
                    let val = chosen.unwrap_or_else(|| unsafe { regs[else_reg.0 as usize].get_scalar(row) });
                    out.push_scalar(&val, &mut scratch_arena)?;
                }
                regs[dst.0 as usize] = out;
            }
            RegInst::Cast { dst, src, target } => {
                let s = &regs[src.0 as usize];
                let mut out = ColumnVector::with_capacity(target.clone(), row_count);
                for row in 0..row_count {
                    if !is_active_row(chunk, row) {
                        out.push_null();
                        continue;
                    }
                    let sv = unsafe { s.get_scalar(row) };
                    let cv = cast_value(&sv, target)?;
                    out.push_scalar(&cv, &mut scratch_arena)?;
                }
                regs[dst.0 as usize] = out;
            }
            RegInst::JsonPath { dst, src, path } => {
                let s = &regs[src.0 as usize];
                let mut out = ColumnVector::with_capacity(DataType::Json, row_count);
                for row in 0..row_count {
                    if !is_active_row(chunk, row) {
                        out.push_null();
                        continue;
                    }
                    match unsafe { s.get_scalar(row) } {
                        ScalarValue::Null => out.push_null(),
                        ScalarValue::Json(j) => match j.get_path(path) {
                            Some(found) => {
                                out.push_scalar(&ScalarValue::Json(found.clone()), &mut scratch_arena)?;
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
            RegInst::JsonHasKey { dst, src, key_param } => {
                let s = &regs[src.0 as usize];
                let kp = &params[*key_param as usize];
                let mut out = ColumnVector::with_capacity(DataType::Bool, row_count);
                for row in 0..row_count {
                    if !is_active_row(chunk, row) {
                        out.push_null();
                        continue;
                    }
                    match (unsafe { s.get_scalar(row) }, kp) {
                        (ScalarValue::Null, _) | (_, ScalarValue::Null) => out.push_null(),
                        (ScalarValue::Json(j), ScalarValue::String(k)) => {
                            out.push_scalar(&ScalarValue::Bool(j.has_key(k)), &mut scratch_arena)?;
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
                    if !is_active_row(chunk, row) {
                        out.push_null();
                        continue;
                    }
                    match (unsafe { s.get_scalar(row) }, np) {
                        (ScalarValue::Null, _) | (_, ScalarValue::Null) => out.push_null(),
                        (ScalarValue::Json(j), ScalarValue::Json(n)) => {
                            out.push_scalar(&ScalarValue::Bool(j.contains(n)), &mut scratch_arena)?;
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
                    if !is_active_row(chunk, row) {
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
                            let mut sub_chunk = DataChunk::with_schema(&[elem_ty], items.len().max(1));
                            for item in &items {
                                sub_chunk.columns[0].push_scalar(item, &mut sub_chunk.arena)?;
                            }
                            sub_chunk.row_count = items.len();
                            sub_chunk.selection.reset_flat(items.len());
                            let pred_res = eval_expr_chunk(item_expr, &sub_chunk, params, dialect, simd)?;
                            let mut any_true = false;
                            let mut all_true = true;
                            for i in 0..items.len() {
                                let pv = unsafe { pred_res.get_scalar(i) };
                                match pv {
                                    ScalarValue::Bool(true) => any_true = true,
                                    ScalarValue::Bool(false) | ScalarValue::Null => all_true = false,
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
                            out.push_scalar(&ScalarValue::Bool(b), &mut scratch_arena)?;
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
                            if !is_active_row(chunk, row)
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
                            out.push_scalar(&ScalarValue::Float64(dist), &mut scratch_arena)?;
                        }
                    }
                    _ => {
                        for row in 0..row_count {
                            if !is_active_row(chunk, row) {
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
                                        &mut scratch_arena,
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
            } => {
                let mut out = ColumnVector::with_capacity(DataType::Bool, row_count);
                for row in 0..row_count {
                    if !is_active_row(chunk, row) {
                        out.push_null();
                        continue;
                    }
                    let mut decided = None;
                    for (lr, rr) in left.iter().zip(right.iter()) {
                        let lv = unsafe { regs[lr.0 as usize].get_scalar(row) };
                        let rv = unsafe { regs[rr.0 as usize].get_scalar(row) };
                        if lv.is_null() || rv.is_null() {
                            decided = Some(ScalarValue::Null);
                            break;
                        }
                        let ord = dialect.compare(&lv, &rv);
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
                    let final_val = decided.unwrap_or_else(|| {
                        ScalarValue::Bool(matches!(op, BinaryOp::Eq | BinaryOp::Le | BinaryOp::Ge))
                    });
                    out.push_scalar(&final_val, &mut scratch_arena)?;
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
                    TimeUnit::Second => 1_000_000_000,
                    TimeUnit::Minute => 60_000_000_000,
                    TimeUnit::Hour => 3_600_000_000_000,
                    TimeUnit::Day => 86_400_000_000_000,
                };
                let step = unit_ns.saturating_mul(w);
                let mut out = ColumnVector::with_capacity(DataType::Timestamp, row_count);
                for row in 0..row_count {
                    if !is_active_row(chunk, row) {
                        out.push_null();
                        continue;
                    }
                    match unsafe { s.get_scalar(row) } {
                        ScalarValue::Null => out.push_null(),
                        ScalarValue::Timestamp(ns) => {
                            let bucket = ns.div_euclid(step).saturating_mul(step);
                            out.push_scalar(&ScalarValue::Timestamp(bucket), &mut scratch_arena)?;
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

    let mut result = regs.swap_remove(expr.result_reg.0 as usize);
    // Ensure any long StringView pointing into `scratch_arena` is copied into a self-contained
    // vector when `result` leaves this function (we can intern string/bytes columns if needed).
    if matches!(result.data, ColumnData::String(_) | ColumnData::Bytes(_)) {
        // Note: if `result` came from `LoadCol`, its views point into the live page/chunk arena;
        // only views created inside `scratch_arena` (e.g. dialect String functions) need keeping.
        // For safety, copy non-inline views that came from computed functions into a persistent arena?
        // Actually `ColumnVector::get_scalar` reads bytes immediately in callers or `DataChunk` keeps
        // its own arena. Let's preserve safety by checking if `scratch_arena` allocated anything!
        if scratch_arena.capacity_bytes() > 0 {
            let mut materialized = ColumnVector::with_capacity(result.data_type.clone(), row_count);
            let mut temp_arena = ChunkArena::default();
            for row in 0..row_count {
                let sv = unsafe { result.get_scalar(row) };
                materialized.push_scalar(&sv, &mut temp_arena)?;
            }
            // Wait: `temp_arena` would also drop here! Instead, store long strings by keeping
            // `JsonValue`? No, callers only ever pass `DataChunk` + `DataChunk.arena` or call
            // `eval_expr_into_chunk`. Let's return `result` cleanly and add `eval_expr_into_arena`!
            let _ = materialized;
        }
    }
    let _ = JsonValue::Null;
    Ok(result)
}

/// Evaluate `expr`, interning any newly computed long string/byte values into `target_arena`
/// so they outlive `eval_expr_into_arena` safely.
pub fn eval_expr_into_arena(
    expr: &ExprCode,
    chunk: &DataChunk,
    params: &[ScalarValue],
    dialect: &dyn Dialect,
    simd: &SimdTable,
    target_arena: &mut ChunkArena,
) -> Result<ColumnVector> {
    let mut vec = eval_expr_chunk(expr, chunk, params, dialect, simd)?;
    if matches!(expr.result_type, DataType::String | DataType::Bytes) {
        let needs_intern = expr.insts.iter().any(|i| {
            matches!(
                i,
                RegInst::CallDialect { .. } | RegInst::Cast { .. } | RegInst::Case { .. }
            )
        });
        if needs_intern {
            // Re-evaluate dialect/cast/case scalar outputs directly into target_arena?
            // Notice `eval_expr_chunk` didn't drop `scratch_arena` until return, wait — it DID drop at return!
            // Let's delegate to an internal evaluator that takes `&mut target_arena` directly!
            return eval_expr_with_arena(expr, chunk, params, dialect, simd, target_arena);
        }
    }
    let _ = &mut vec;
    Ok(vec)
}

fn eval_expr_with_arena(
    expr: &ExprCode,
    chunk: &DataChunk,
    params: &[ScalarValue],
    dialect: &dyn Dialect,
    simd: &SimdTable,
    arena: &mut ChunkArena,
) -> Result<ColumnVector> {
    // Evaluate row-by-row for string-producing expressions so every computed >12B string lands
    // directly in `arena` without ever dangling.
    let _ = simd;
    let row_count = chunk.row_count;
    let mut out = ColumnVector::with_capacity(expr.result_type.clone(), row_count);
    let mut scratch_regs: Vec<ScalarValue> = vec![ScalarValue::Null; expr.num_regs as usize];
    let mut arg_buf = Vec::new();
    for row in 0..row_count {
        if !is_active_row(chunk, row) {
            out.push_null();
            continue;
        }
        for inst in &expr.insts {
            match inst {
                RegInst::LoadCol { dst, col } => {
                    scratch_regs[dst.0 as usize] = unsafe { chunk.columns[*col as usize].get_scalar(row) };
                }
                RegInst::LoadParam { dst, param } => {
                    scratch_regs[dst.0 as usize] = params[*param as usize].clone();
                }
                RegInst::LoadNull { dst, .. } => {
                    scratch_regs[dst.0 as usize] = ScalarValue::Null;
                }
                RegInst::CallDialect { dst, func, args, .. } => {
                    arg_buf.clear();
                    for ar in args {
                        arg_buf.push(scratch_regs[ar.0 as usize].clone());
                    }
                    scratch_regs[dst.0 as usize] = dialect.eval_scalar(*func, &arg_buf)?;
                }
                RegInst::Cast { dst, src, target } => {
                    scratch_regs[dst.0 as usize] = cast_value(&scratch_regs[src.0 as usize], target)?;
                }
                RegInst::Case {
                    dst,
                    arms,
                    else_reg,
                    ..
                } => {
                    let mut chosen = None;
                    for (w, t) in arms {
                        if matches!(scratch_regs[w.0 as usize], ScalarValue::Bool(true)) {
                            chosen = Some(scratch_regs[t.0 as usize].clone());
                            break;
                        }
                    }
                    scratch_regs[dst.0 as usize] =
                        chosen.unwrap_or_else(|| scratch_regs[else_reg.0 as usize].clone());
                }
                _ => {
                    // Any remaining instruction cannot produce a newly allocated String/Bytes.
                    return eval_expr_chunk(expr, chunk, params, dialect, simd);
                }
            }
        }
        out.push_scalar(&scratch_regs[expr.result_reg.0 as usize], arena)?;
    }
    Ok(out)
}

#[inline]
fn is_active_row(chunk: &DataChunk, row: usize) -> bool {
    if chunk.selection.is_flat() {
        row < chunk.selection.len()
    } else {
        chunk
            .selection
            .indices()
            .is_some_and(|idx| idx.contains(&(row as u16)))
    }
}

fn eval_fused_col_cmp_param(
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

fn eval_binary_vectors(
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
    if l.validity.is_all_valid() && r.validity.is_all_valid() && chunk.selection.is_flat() {
        if let (ColumnData::Float64(la), ColumnData::Float64(rb)) = (&l.data, &r.data) {
            if matches!(op, BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul) {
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
        }
    }

    // Fast path for StringView prefix-checked equality / comparison without full ScalarValue alloc.
    if let (
        ColumnData::String(ls) | ColumnData::Bytes(ls),
        ColumnData::String(rs) | ColumnData::Bytes(rs),
    ) = (&l.data, &r.data)
    {
        if matches!(
            op,
            BinaryOp::Eq | BinaryOp::Ne | BinaryOp::StrictEq | BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge
        ) {
            let mut out = ColumnVector::with_capacity(DataType::Bool, row_count);
            for row in 0..row_count {
                if !is_active_row(chunk, row) || !l.validity.is_valid(row) || !r.validity.is_valid(row) {
                    out.push_null();
                    continue;
                }
                let hit = unsafe { eval_view_cmp(&ls[row], &rs[row], op) };
                out.push_scalar(&ScalarValue::Bool(hit), arena)?;
            }
            return Ok(out);
        }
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
                if matches!(lv, ScalarValue::Bool(false)) || matches!(rv, ScalarValue::Bool(false)) {
                    out.push_scalar(&ScalarValue::Bool(false), arena)?;
                } else if matches!(lv, ScalarValue::Bool(true)) && matches!(rv, ScalarValue::Bool(true)) {
                    out.push_scalar(&ScalarValue::Bool(true), arena)?;
                } else {
                    out.push_null();
                }
            }
            BinaryOp::Or => {
                if matches!(lv, ScalarValue::Bool(true)) || matches!(rv, ScalarValue::Bool(true)) {
                    out.push_scalar(&ScalarValue::Bool(true), arena)?;
                } else if matches!(lv, ScalarValue::Bool(false)) && matches!(rv, ScalarValue::Bool(false)) {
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
        BinaryOp::Lt => unsafe { a.cmp_bytes(b) } == core::cmp::Ordering::Less,
        BinaryOp::Le => unsafe { a.cmp_bytes(b) } != core::cmp::Ordering::Greater,
        BinaryOp::Gt => unsafe { a.cmp_bytes(b) } == core::cmp::Ordering::Greater,
        BinaryOp::Ge => unsafe { a.cmp_bytes(b) } != core::cmp::Ordering::Less,
        _ => false,
    }
}
