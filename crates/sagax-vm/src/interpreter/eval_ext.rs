//! Extended expression instruction handlers (`Case`, `LogicLazy`, `CallDialect`, `Json*`, `ListPred`, `ListAgg`, `Distance`, `TupleCmp`, `TimeBucket`).

use sagax_core::{DataType, Dialect, FuncId, ParamValue, Result, SagaxError, ScalarValue};
use sagax_data::vector::ColumnData;
use sagax_data::{ChunkArena, ColumnVector, DataChunk};
use sagax_plan::reference::{eval_agg_values, eval_distance};
use sagax_plan::{BinaryOp, DistanceMetric, TimeUnit};

use super::eval::{Env, eval_child};
use super::helpers::{EvalView, is_row_active};
use super::pool::{ExprScratch, NestBufs, RegFile, begin};
use super::prepared::PreparedParamTables;
use crate::bytecode::{ExprCode, RegId, RegInst};

/// The scratch of nested expression `i`; every slot is sized before the instruction runs.
fn slot(children: &mut [ExprScratch], i: usize) -> Result<&mut ExprScratch> {
    children
        .get_mut(i)
        .ok_or_else(|| SagaxError::Execution("a nested expression has no scratch".to_owned()))
}

/// `taken` value of a row no `Case` arm took.
const NO_ARM: u32 = u32::MAX;

#[allow(clippy::too_many_arguments)]
pub(super) fn eval_extended_inst(
    inst: &RegInst,
    expr: &ExprCode,
    rf: &RegFile<'_>,
    env: &Env<'_, '_>,
    scratch_arena: &mut ChunkArena,
    tables: &mut PreparedParamTables,
    (children, bufs): (&mut [ExprScratch], &mut NestBufs),
    out_col: &mut ColumnVector,
) -> Result<()> {
    let view = env.view;
    let row_count = view.row_count;
    let active_bmp = env.active;
    let params = env.params;
    let dialect = env.dialect;
    let simd = env.simd;
    match inst {
        RegInst::CallDialect {
            dst: _,
            func,
            args,
            ret_type,
            ..
        } => {
            eval_call_dialect_vec(
                dialect,
                *func,
                args,
                ret_type,
                rf,
                view,
                active_bmp,
                scratch_arena,
                out_col,
            )?;
        }
        RegInst::Case {
            dst: _,
            arms,
            else_expr,
            ret_type,
        } => {
            // Each condition runs only over the rows the earlier arms left undecided, and each
            // value only over the rows its arm took, as the reference evaluator does.
            let n = arms.len();
            bufs.undecided.clear();
            bufs.undecided.extend(
                (0..row_count)
                    .filter(|&r| is_row_active(active_bmp, row_count, r))
                    .map(|r| r as u16),
            );
            bufs.taken.clear();
            bufs.taken.resize(row_count, NO_ARM);
            for (arm_idx, (w, t)) in arms.iter().enumerate() {
                if bufs.undecided.is_empty() {
                    break;
                }
                // Speculate over the parent view (and its SIMD kernels): evaluation is pure, so a
                // success equals the selected-rows result. Only a fallible condition that failed
                // is run again over the undecided rows, so an error comes only from such a row.
                let flat = eval_child(
                    slot(children, arm_idx)?,
                    w,
                    view,
                    env,
                    scratch_arena,
                    tables,
                );
                if let Err(e) = flat {
                    if arm_idx == 0 || !w.fallible {
                        return Err(e);
                    }
                    bufs.sel.reset_flat(row_count);
                    bufs.sel.set_indices(&bufs.undecided);
                    let sub = view.with_selection(&bufs.sel);
                    eval_child(
                        slot(children, arm_idx)?,
                        w,
                        &sub,
                        env,
                        scratch_arena,
                        tables,
                    )?;
                }
                bufs.arm_rows.clear();
                bufs.still.clear();
                let cond = &slot(children, arm_idx)?.result;
                for &r in &bufs.undecided {
                    // SAFETY: the condition column covers every row of `view`, and its views point
                    // into the child's arena, which outlives this read.
                    if matches!(
                        unsafe { cond.get_scalar(r as usize) },
                        ScalarValue::Bool(true)
                    ) {
                        bufs.taken[r as usize] = arm_idx as u32;
                        bufs.arm_rows.push(r);
                    } else {
                        bufs.still.push(r);
                    }
                }
                core::mem::swap(&mut bufs.undecided, &mut bufs.still);
                if !bufs.arm_rows.is_empty() {
                    bufs.sel.reset_flat(row_count);
                    bufs.sel.set_indices(&bufs.arm_rows);
                    let sub = view.with_selection(&bufs.sel);
                    eval_child(
                        slot(children, n + arm_idx)?,
                        t,
                        &sub,
                        env,
                        scratch_arena,
                        tables,
                    )?;
                }
            }
            let has_else = !bufs.undecided.is_empty();
            if has_else {
                bufs.sel.reset_flat(row_count);
                bufs.sel.set_indices(&bufs.undecided);
                let sub = view.with_selection(&bufs.sel);
                eval_child(
                    slot(children, 2 * n)?,
                    else_expr,
                    &sub,
                    env,
                    scratch_arena,
                    tables,
                )?;
            }
            begin(out_col, ret_type);
            let out = &mut *out_col;
            for (row, &taken) in bufs.taken.iter().enumerate().take(row_count) {
                if !is_row_active(active_bmp, row_count, row) {
                    out.push_null();
                    continue;
                }
                let src = match taken {
                    NO_ARM if has_else => Some(&slot(children, 2 * n)?.result),
                    NO_ARM => None,
                    arm => Some(&slot(children, n + arm as usize)?.result),
                };
                match src {
                    None => out.push_null(),
                    // Same type: copy the row without building an owned value.
                    Some(c) if c.data_type == out.data_type => {
                        out.append_range(c, row, row + 1, Some(scratch_arena))?;
                    }
                    Some(c) => {
                        // SAFETY: `c` covers every row of `view`, and its views point into the
                        // child's arena, which outlives this read.
                        let val = unsafe { c.get_scalar(row) };
                        out.push_scalar(&val, scratch_arena)?;
                    }
                }
            }
        }
        RegInst::LogicLazy {
            dst: _,
            is_and,
            left,
            right,
        } => {
            let l = rf.col(*left);
            bufs.undecided.clear();
            for row in 0..row_count {
                if !is_row_active(active_bmp, row_count, row) {
                    continue;
                }
                let lv = unsafe { l.get_scalar(row) };
                let short = (*is_and && matches!(lv, ScalarValue::Bool(false)))
                    || (!*is_and && matches!(lv, ScalarValue::Bool(true)));
                if !short {
                    bufs.undecided.push(row as u16);
                }
            }
            let r_vec = if bufs.undecided.is_empty() {
                None
            } else {
                bufs.sel.reset_flat(row_count);
                bufs.sel.set_indices(&bufs.undecided);
                let sub = view.with_selection(&bufs.sel);
                let child = slot(children, 0)?;
                eval_child(child, right, &sub, env, scratch_arena, tables)?;
                Some(&child.result)
            };
            begin(out_col, &DataType::Bool);
            let out = &mut *out_col;
            for row in 0..row_count {
                if !is_row_active(active_bmp, row_count, row) {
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
        }
        RegInst::ListAgg {
            dst,
            src,
            kind,
            inner_col,
        } => {
            let s = rf.col(*src);
            let out_ty = expr.reg_types[dst.0 as usize].clone();
            begin(out_col, &out_ty);
            let out = &mut *out_col;
            for row in 0..row_count {
                if !is_row_active(active_bmp, row_count, row) {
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
                    other => return Err(SagaxError::Execution(format!("ListAgg on {other:?}"))),
                }
            }
        }
        RegInst::ListPred {
            dst: _,
            kind,
            src,
            item_expr,
        } => {
            let s = rf.col(*src);
            begin(out_col, &DataType::Bool);
            let out = &mut *out_col;
            for row in 0..row_count {
                if !is_row_active(active_bmp, row_count, row) {
                    out.push_null();
                    continue;
                }
                if !s.validity.is_valid(row) {
                    out.push_null();
                    continue;
                }
                let ColumnData::List { offsets, child, .. } = &s.data else {
                    return Err(SagaxError::Execution(
                        "a list predicate needs a list value".to_owned(),
                    ));
                };
                {
                    {
                        let Some(&[start, end]) = offsets.get(row..row + 2) else {
                            return Err(SagaxError::Execution(
                                "a list value has no offsets for its row".to_owned(),
                            ));
                        };
                        let (start, end) = (start as usize, end as usize);
                        let len = end - start;
                        let slot = slot(children, 0)?;
                        // The items chunk leaves the slot while the item expression runs and
                        // keeps this list predicate's own element type across rows and chunks.
                        let mut sub_chunk = core::mem::replace(&mut slot.items, DataChunk::empty());
                        sub_chunk.reset_for_schema(core::slice::from_ref(&child.data_type), 0);
                        let appended = sub_chunk.columns[0].append_range(child, start, end, None);
                        sub_chunk.row_count = len;
                        sub_chunk.selection.reset_flat(len);
                        let evaluated = appended.and_then(|()| {
                            eval_child(
                                slot,
                                item_expr,
                                &EvalView::from_chunk(&sub_chunk),
                                env,
                                scratch_arena,
                                tables,
                            )
                        });
                        slot.items = sub_chunk;
                        evaluated?;
                        let pred_res = &slot.result;
                        let mut any_true = false;
                        let mut any_false = false;
                        let mut saw_null = false;
                        for i in 0..len {
                            // SAFETY: the item expression ran over `len` rows, so the result
                            // covers `0..len`, and its views point into the slot's arena.
                            match unsafe { pred_res.get_scalar(i) } {
                                ScalarValue::Bool(true) => any_true = true,
                                ScalarValue::Bool(false) => any_false = true,
                                ScalarValue::Null => saw_null = true,
                                _ => {
                                    return Err(SagaxError::Execution(
                                        "a list predicate must produce true, false or null"
                                            .to_owned(),
                                    ));
                                }
                            }
                        }
                        let res = match kind {
                            0 => {
                                if any_true {
                                    Some(true)
                                } else if saw_null {
                                    None
                                } else {
                                    Some(false)
                                }
                            }
                            1 => {
                                if any_false {
                                    Some(false)
                                } else if saw_null {
                                    None
                                } else {
                                    Some(true)
                                }
                            }
                            _ => {
                                if any_true {
                                    Some(false)
                                } else if saw_null {
                                    None
                                } else {
                                    Some(true)
                                }
                            }
                        };
                        match res {
                            Some(b) => out.push_scalar(&ScalarValue::Bool(b), scratch_arena)?,
                            None => out.push_null(),
                        }
                    }
                }
            }
        }
        RegInst::Distance {
            dst: _,
            metric,
            left,
            right,
        } => {
            let l = rf.col(*left);
            let r = rf.col(*right);
            begin(out_col, &DataType::Float64);
            let out = &mut *out_col;
            match (&l.data, &r.data) {
                (
                    ColumnData::FixedVector { dim: dl, data: la },
                    ColumnData::FixedVector { dim: dr, data: rb },
                ) if dl == dr => {
                    let d = *dl as usize;
                    for row in 0..row_count {
                        if !is_row_active(active_bmp, row_count, row)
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
                        if !is_row_active(active_bmp, row_count, row) {
                            out.push_null();
                            continue;
                        }
                        match (unsafe { l.get_scalar(row) }, unsafe { r.get_scalar(row) }) {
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
        }
        RegInst::TupleCmp {
            dst: _,
            op,
            left,
            right,
            orders,
        } => {
            begin(out_col, &DataType::Bool);
            let out = &mut *out_col;
            for row in 0..row_count {
                if !is_row_active(active_bmp, row_count, row) {
                    out.push_null();
                    continue;
                }
                let mut decided = None;
                for (i, (lr, rr)) in left.iter().zip(right.iter()).enumerate() {
                    let lv = unsafe { rf.col(*lr).get_scalar(row) };
                    let rv = unsafe { rf.col(*rr).get_scalar(row) };
                    let (dir, nulls) = orders
                        .get(i)
                        .copied()
                        .unwrap_or((sagax_core::SortDir::Asc, sagax_core::NullOrder::NullsFirst));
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
                            let c = dialect.compare(lv.as_param(), rv.as_param());
                            match dir {
                                sagax_core::SortDir::Asc => c,
                                sagax_core::SortDir::Desc => c.reverse(),
                            }
                        }
                    };
                    if ord != core::cmp::Ordering::Equal {
                        let hit = match op {
                            BinaryOp::Eq | BinaryOp::StrictEq => false,
                            BinaryOp::Ne | BinaryOp::StrictNe => true,
                            BinaryOp::Lt | BinaryOp::Le => ord == core::cmp::Ordering::Less,
                            BinaryOp::Gt | BinaryOp::Ge => ord == core::cmp::Ordering::Greater,
                            _ => false,
                        };
                        decided = Some(ScalarValue::Bool(hit));
                        break;
                    }
                }
                let final_val = decided.unwrap_or({
                    ScalarValue::Bool(matches!(
                        op,
                        BinaryOp::Eq | BinaryOp::StrictEq | BinaryOp::Le | BinaryOp::Ge
                    ))
                });
                out.push_scalar(&final_val, scratch_arena)?;
            }
        }
        RegInst::TimeBucket {
            dst: _,
            src,
            unit,
            width_param,
        } => {
            let s = rf.col(*src);
            let w = match params.value(*width_param as usize) {
                ParamValue::Int64(v) if v > 0 => v,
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
            begin(out_col, &DataType::Timestamp);
            let out = &mut *out_col;
            for row in 0..row_count {
                if !is_row_active(active_bmp, row_count, row) {
                    out.push_null();
                    continue;
                }
                match unsafe { s.get_scalar(row) } {
                    ScalarValue::Null => out.push_null(),
                    ScalarValue::Timestamp(ns) => {
                        let bucket = ns.div_euclid(step).checked_mul(step).ok_or_else(|| {
                            SagaxError::Execution("TimeBucket timestamp overflow".to_owned())
                        })?;
                        out.push_scalar(&ScalarValue::Timestamp(bucket), scratch_arena)?;
                    }
                    other => {
                        return Err(SagaxError::Execution(format!("TimeBucket on {other:?}")));
                    }
                }
            }
        }
        _ => unreachable!(),
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn eval_call_dialect_vec(
    dialect: &dyn Dialect,
    func: FuncId,
    args: &[RegId],
    ret_type: &DataType,
    rf: &RegFile<'_>,
    view: &EvalView<'_>,
    active_bmp: Option<&[u64]>,
    scratch_arena: &mut ChunkArena,
    out: &mut ColumnVector,
) -> Result<()> {
    let row_count = view.row_count;
    let mut arg_cols: Vec<Vec<ScalarValue>> = vec![vec![ScalarValue::Null; row_count]; args.len()];
    for (a_idx, ar) in args.iter().enumerate() {
        let reg = rf.col(*ar);
        for (row, dst_slot) in arg_cols[a_idx].iter_mut().enumerate().take(row_count) {
            if is_row_active(active_bmp, row_count, row) {
                *dst_slot = unsafe { reg.get_scalar(row) };
            }
        }
    }
    let col_refs: Vec<&[ScalarValue]> = arg_cols.iter().map(Vec::as_slice).collect();
    let mut mat_sel = Vec::new();
    let sel_opt = if view.selection.is_flat() && view.selection.len() >= row_count {
        None
    } else if let Some(indices) = view.selection.indices() {
        Some(indices)
    } else {
        view.selection.materialize_into(&mut mat_sel);
        Some(mat_sel.as_slice())
    };
    let mut vec_out = Vec::with_capacity(row_count);
    dialect.eval_vector(func, &col_refs, row_count, sel_opt, &mut vec_out)?;

    begin(out, ret_type);
    for (row, val) in vec_out.into_iter().take(row_count).enumerate() {
        if !is_row_active(active_bmp, row_count, row) {
            out.push_null();
        } else {
            out.push_scalar(&val, scratch_arena)?;
        }
    }
    while out.len() < row_count {
        out.push_null();
    }
    Ok(())
}
