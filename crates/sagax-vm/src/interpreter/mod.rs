//! Vectorized register-bytecode interpreter and adaptive filter evaluation.

use sagax_core::{CostClass, Dialect, ParamValue, Result, SagaxError};
use sagax_data::DataChunk;
use sagax_data::vector::ColumnData;
use sagax_simd::SimdTable;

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
mod scalar_ops;

pub use args::{Args, ParamCache};
pub use eval::{
    eval_expr_chunk, eval_expr_chunk_in_arena, eval_expr_chunk_with_tables, eval_expr_into,
};
pub use helpers::eval_expr_into_arena;
pub use pool::{ExprPool, ExprScratch};
pub use prepared::{FilterScratch, PreparedParamTables};

use eval::eval_pred_into;
use helpers::{
    commit_bitmap_selection, should_use_bitmap, try_eval_fused_filter_in_place,
    try_eval_native_multi_filter,
};

#[inline]
fn cost_weight(c: CostClass) -> f64 {
    match c {
        CostClass::Cheap => 1.0,
        CostClass::Medium => 4.0,
        CostClass::Expensive => 16.0,
    }
}

/// Evaluate `predicates` conjunctively against `chunk`, updating `chunk.selection` in place.
///
/// Reorders predicates within contiguous non-fallible segments using observed selectivity per
/// cost weight (`(dropped / evals) / cost_weight`) and switches dynamically between `Indices`
/// and `Bitmap` selection modes around `state.knobs.bitmap_threshold`.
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
    }

    let pred_count = state.filter_orders.get(op).map_or(0, Vec::len);
    for pos in 0..pred_count {
        if chunk.selection.is_empty() {
            break;
        }
        let pred_idx = state.filter_orders[op][pos];
        let before = chunk.selection.len();
        let pred = &predicates[pred_idx];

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
                &state.knobs,
                simd,
                scratch,
            )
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
            let n = chunk.row_count;
            let use_bitmap = should_use_bitmap(&state.knobs, before, n)
                && (chunk.selection.is_flat() || chunk.selection.is_bitmap());
            if use_bitmap {
                let words = n.div_ceil(64);
                scratch.bitmap_words.fill(0);
                scratch.bitmap_words.resize(words, 0);
                if chunk.selection.is_flat() {
                    for (i, &b) in bools.iter().enumerate().take(n) {
                        if res_vec.validity.is_valid(i) && b != 0 {
                            scratch.bitmap_words[i >> 6] |= 1u64 << (i & 63);
                        }
                    }
                } else if let Some(prev_words) = chunk.selection.bitmap_words() {
                    for (w_idx, &prev_w) in prev_words.iter().enumerate().take(words) {
                        let mut pw = prev_w;
                        let mut next_w = 0u64;
                        while pw != 0 {
                            let bit = pw.trailing_zeros() as usize;
                            let r = (w_idx << 6) + bit;
                            if r < n && res_vec.validity.is_valid(r) && bools[r] != 0 {
                                next_w |= 1u64 << bit;
                            }
                            pw &= pw - 1;
                        }
                        scratch.bitmap_words[w_idx] = next_w;
                    }
                }
                commit_bitmap_selection(
                    &scratch.bitmap_words,
                    n,
                    &state.knobs,
                    &mut chunk.selection,
                    &mut scratch.indices,
                );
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
            ord[start..end].sort_by(|&a, &b| {
                let score = |idx: usize| -> f64 {
                    let ev = evals.get(idx).copied().unwrap_or(0).max(1) as f64;
                    let dr = drops.get(idx).copied().unwrap_or(0) as f64;
                    (dr / ev) / cost_weight(predicates[idx].cost)
                };
                score(b)
                    .total_cmp(&score(a))
                    .then_with(|| (predicates[a].cost as u8).cmp(&(predicates[b].cost as u8)))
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
