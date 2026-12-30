//! Vectorized register-bytecode interpreter and adaptive filter evaluation.

use sagax_core::{Dialect, ParamValue, Result, SagaxError};
use sagax_data::vector::ColumnData;
use sagax_data::{ColumnVector, DataChunk, SelectionMode};
use sagax_simd::SimdTable;
use sagax_simd::gate::{self, Prim};

use crate::state::ExecutionKnobs;

use crate::bytecode::{ExprCode, RegInst};
use crate::state::PipelineState;

mod args;
mod eval;
mod eval_ext;
mod helpers;
mod like;
mod pool;
mod prepared;
#[cfg(test)]
mod prepared_tests;
mod prims;
#[cfg(test)]
mod prims_tests;

pub use args::{Args, ParamCache};
pub use eval::{
    eval_expr_chunk, eval_expr_chunk_in_arena, eval_expr_chunk_with_tables, eval_expr_into,
};
pub use helpers::eval_expr_into_arena;
pub use pool::{ExprPool, ExprScratch, placeholder};
pub use prepared::{FilterScratch, PreparedParamTables};

use eval::eval_pred_into;
use helpers::{keep_words, try_eval_fused_filter_in_place, try_eval_native_multi_filter};
use prims::Form;

/// The form the knobs force, if any (a test override): bits for `SelectionMode::Bitmap`, indices
/// for a threshold of 1.0 or above.
fn forced_form(knobs: &ExecutionKnobs) -> Option<Form> {
    if knobs.selection_mode == SelectionMode::Bitmap {
        Some(Form::Bits)
    } else if knobs.bitmap_threshold >= 1.0 {
        Some(Form::Idx)
    } else {
        None
    }
}

/// The primitive that serves a filter part, when one does.
fn part_prim(pred: &ExprCode, columns: &[ColumnVector]) -> Option<Prim> {
    let [RegInst::FusedColCmpParam { col, .. }] = pred.insts.as_slice() else {
        return None;
    };
    match &columns.get(*col as usize)?.data {
        ColumnData::Int64(_) | ColumnData::Timestamp(_) => Some(Prim::CmpI64),
        ColumnData::Float64(_) => Some(Prim::CmpF64),
        _ => None,
    }
}

/// The form the part at order position `pos` writes its survivors in: bits when the part after
/// it takes the block body, indices otherwise. The next part takes the block body when its
/// primitive has a measured crossover on this tier and the share of the chunk that entered it in
/// the previous chunk is at or above it; a part with no measured crossover always runs indexed.
/// The last part writes indices, which the consumers of the chunk read.
fn output_form(
    knobs: &ExecutionKnobs,
    simd: &SimdTable,
    predicates: &[ExprCode],
    order: &[usize],
    shares: &[f64],
    columns: &[ColumnVector],
    pos: usize,
) -> Form {
    let Some(&next) = order.get(pos + 1) else {
        return Form::Idx;
    };
    if let Some(form) = forced_form(knobs) {
        return form;
    }
    let block = part_prim(&predicates[next], columns)
        .and_then(|prim| gate::bitmap_crossover(simd.tier, prim))
        .is_some_and(|crossover| shares.get(pos + 1).is_some_and(|&s| s >= crossover));
    if block { Form::Bits } else { Form::Idx }
}

/// Evaluate `predicates` conjunctively against `chunk`, updating `chunk.selection` in place.
///
/// Reorders predicates within contiguous non-fallible segments using observed selectivity per
/// cost weight (`(dropped / evals) / weight`, the weight from the gate for the tier) and writes
/// each part's survivors as bits or indices from the share that entered the next part in the
/// previous chunk.
pub fn eval_filter_stage(
    op_index: u16,
    predicates: &[ExprCode],
    chunk: &mut DataChunk,
    params: &[ParamValue<'_>],
    dialect: &dyn Dialect,
    simd: &SimdTable,
    state: &mut PipelineState,
) -> Result<()> {
    let mut scratch = FilterScratch::default();
    let mut tables = PreparedParamTables::default();
    let mut cache = ParamCache::default();
    cache.reset(params.len());
    eval_filter_stage_with_scratch(
        op_index,
        predicates,
        chunk,
        cache.args(params),
        dialect,
        simd,
        state,
        &mut scratch,
        &mut tables,
    )
}

/// Evaluate `predicates` reusing caller-owned [`FilterScratch`] and [`PreparedParamTables`].
#[allow(clippy::too_many_arguments)]
pub fn eval_filter_stage_with_scratch(
    op_index: u16,
    predicates: &[ExprCode],
    chunk: &mut DataChunk,
    params: Args<'_>,
    dialect: &dyn Dialect,
    simd: &SimdTable,
    state: &mut PipelineState,
    scratch: &mut FilterScratch,
    tables: &mut PreparedParamTables,
) -> Result<()> {
    let rows_in = chunk.active_len();
    if rows_in == 0 || predicates.is_empty() {
        if let Some(slot) = state.filter_last_selectivity.get_mut(op_index as usize) {
            *slot = if rows_in == 0 { 0.0 } else { 1.0 };
        }
        state.record_op(op_index, rows_in, rows_in);
        return Ok(());
    }

    // Native Cranelift short-circuiting filter kernel fast path.
    if try_eval_native_multi_filter(op_index, predicates, chunk, params, &state.native, scratch) {
        state.record_native_call();
        let rows_out = chunk.active_len();
        if let Some(slot) = state.filter_last_selectivity.get_mut(op_index as usize) {
            *slot = rows_out as f64 / rows_in.max(1) as f64;
        }
        state.record_op(op_index, rows_in, rows_out);
        return Ok(());
    }

    // Initialize adaptive predicate order and counters once per Filter operator.
    let op = op_index as usize;
    if let Some(ord) = state.filter_orders.get_mut(op)
        && ord.len() != predicates.len()
    {
        ord.clear();
        ord.extend(0..predicates.len());
        if let Some(d) = state.filter_drops.get_mut(op) {
            d.clear();
            d.resize(predicates.len(), 0);
        }
        if let Some(e) = state.filter_evals.get_mut(op) {
            e.clear();
            e.resize(predicates.len(), 0);
        }
        if let Some(sh) = state.filter_shares.get_mut(op) {
            sh.clear();
            sh.resize(predicates.len(), 0.0);
        }
    }

    let pred_count = state.filter_orders.get(op).map_or(0, Vec::len);
    for pos in 0..pred_count {
        if chunk.selection.is_empty() {
            break;
        }
        let pred_idx = state.filter_orders[op][pos];
        let before = chunk.selection.len();
        let pred = &predicates[pred_idx];
        let form = output_form(
            &state.knobs,
            simd,
            predicates,
            &state.filter_orders[op],
            state.filter_shares.get(op).map_or(&[], Vec::as_slice),
            &chunk.columns,
            pos,
        );
        if let Some(share) = state.filter_shares.get_mut(op).and_then(|v| v.get_mut(pos)) {
            *share = before as f64 / chunk.row_count.max(1) as f64;
        }

        let fast_handled = if let [
            RegInst::FusedColCmpParam {
                col,
                op: cmp_op,
                param,
                ..
            },
        ] = pred.insts.as_slice()
        {
            try_eval_fused_filter_in_place(
                &chunk.columns[*col as usize],
                *cmp_op,
                params.value(*param as usize),
                chunk.row_count,
                &mut chunk.selection,
                form,
                dialect,
                simd,
                scratch,
            )?
        } else {
            false
        };

        if !fast_handled {
            scratch.arena.reset();
            let slot = &mut scratch.pool.exprs(op_index, predicates.len())[pred_idx];
            let res_vec = eval_pred_into(
                pred,
                chunk,
                params,
                dialect,
                simd,
                slot,
                tables,
                &mut scratch.arena,
            )?;
            let ColumnData::Bool(bools) = &res_vec.data else {
                return Err(SagaxError::Execution(
                    "filter predicate did not produce Bool column".to_owned(),
                ));
            };
            if form == Form::Bits {
                let n = chunk.row_count;
                keep_words(
                    &chunk.selection,
                    bools,
                    &res_vec.validity,
                    n,
                    &mut scratch.bitmap_words,
                );
                chunk.selection.set_from_bitmap(&scratch.bitmap_words, n);
            } else {
                chunk
                    .selection
                    .filter_in_place(|row| res_vec.validity.is_valid(row) && bools[row] != 0);
            }
        }

        let after = chunk.selection.len();
        let dropped = (before - after) as u64;
        if let Some(ev) = state
            .filter_evals
            .get_mut(op)
            .and_then(|v| v.get_mut(pred_idx))
        {
            *ev += before as u64;
        }
        if let Some(dr) = state
            .filter_drops
            .get_mut(op)
            .and_then(|v| v.get_mut(pred_idx))
        {
            *dr += dropped;
        }
    }

    // Reorder within each contiguous run of non-fallible predicates by selectivity / cost.
    if let (Some(evals), Some(drops), Some(ord)) = (
        state.filter_evals.get(op),
        state.filter_drops.get(op),
        state.filter_orders.get_mut(op),
    ) {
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
            // The part index is the last key, so the order never depends on the sort's pivots.
            ord[start..end].sort_unstable_by(|&a, &b| {
                let score = |idx: usize| -> f64 {
                    let ev = evals.get(idx).copied().unwrap_or(0).max(1) as f64;
                    let dr = drops.get(idx).copied().unwrap_or(0) as f64;
                    (dr / ev) / gate::cost_weight(simd.tier, predicates[idx].cost)
                };
                score(b)
                    .total_cmp(&score(a))
                    .then_with(|| (predicates[a].cost as u8).cmp(&(predicates[b].cost as u8)))
                    .then_with(|| a.cmp(&b))
            });
            start = end;
        }
    }

    let rows_out = chunk.active_len();
    if let Some(slot) = state.filter_last_selectivity.get_mut(op) {
        *slot = rows_out as f64 / rows_in.max(1) as f64;
    }
    state.record_op(op_index, rows_in, rows_out);
    Ok(())
}
