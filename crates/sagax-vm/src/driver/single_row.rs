//! Zero-allocation single-document filter evaluator reusing [`DriverScratch`] in place.

use sagax_core::{Dialect, ParamValue, Result, SagaxError};
use sagax_data::{
    DataChunk, DecodeTarget, FallbackDecoder, LayoutDecoder, LayoutId, LayoutRegistry, RowEntry,
};
use sagax_simd::SimdTable;

use super::DriverScratch;
use crate::bytecode::{BytecodeProgram, PipelineSink, PipelineSource, RegInst, StageOp};
use crate::interpreter::eval_filter_stage_with_scratch;
use crate::state::{ExecutionKnobs, NativeHooks};

fn supports_single_row_fast_path(program: &BytecodeProgram) -> bool {
    let [pipe] = program.pipelines.as_slice() else {
        return false;
    };
    let PipelineSource::Scan {
        include_meta: false,
        ..
    } = &pipe.source
    else {
        return false;
    };
    if !matches!(pipe.sink, PipelineSink::Emit { .. }) || pipe.stages.is_empty() {
        return false;
    }
    let mut seen_project = false;
    for stage in &pipe.stages {
        match stage {
            StageOp::Filter { .. } => {
                if seen_project {
                    return false;
                }
            }
            StageOp::Project { exprs, .. } => {
                seen_project = true;
                let all_load_col = exprs.iter().all(|expr| {
                    matches!(
                        expr.insts.as_slice(),
                        [RegInst::LoadCol { dst, .. }] if *dst == expr.result_reg
                    )
                });
                if !all_load_col {
                    return false;
                }
            }
            _ => return false,
        }
    }
    true
}

/// Evaluate a flat `Scan -> Filter* -> LoadCol-Project* -> Emit` bytecode program against a single
/// [`RowEntry`] without constructing a [`super::PipelineDriver`] or cloning `Arc` handles.
///
/// Returns `Ok(None)` when the program shape requires the full resumable [`super::PipelineDriver`].
#[allow(clippy::too_many_arguments)]
pub fn eval_single_row_filter(
    program: &BytecodeProgram,
    params: &[ParamValue<'_>],
    entry: &RowEntry<'_>,
    dialect: &dyn Dialect,
    layouts: &LayoutRegistry,
    fallback: Option<&dyn FallbackDecoder>,
    simd: &SimdTable,
    knobs: ExecutionKnobs,
    scratch: &mut DriverScratch,
) -> Result<Option<bool>> {
    if !supports_single_row_fast_path(program) {
        return Ok(None);
    }

    if params.len() != program.param_types.len() {
        return Err(SagaxError::ParamMismatch {
            slot: 0,
            reason: format!(
                "expected {} parameters, got {}",
                program.param_types.len(),
                params.len()
            ),
        });
    }
    scratch.params.clear();
    for (i, (p, expected)) in params.iter().zip(program.param_types.iter()).enumerate() {
        if !p.matches_type(expected) {
            return Err(SagaxError::ParamMismatch {
                slot: i as u16,
                reason: format!("expected {expected:?}"),
            });
        }
        scratch.params.push(p.to_owned());
    }
    // vertexia: the tables index `scratch.params`, which is rebuilt from the borrowed arguments on
    // every call, and a host may pass different contents at the same address and length, so the
    // tables are rebuilt per call. Reuse them across calls with the same slice once the
    // arguments are borrowed for the whole run and cannot change underneath the tables.
    scratch.param_tables.clear();

    let pipe = &program.pipelines[0];
    let PipelineSource::Scan {
        collection,
        projection,
        schema,
        pred_cols,
        ..
    } = &pipe.source
    else {
        return Ok(None);
    };

    let layout_id = LayoutId::CollectionValue(*collection);
    let spec = layouts
        .get(layout_id)
        .ok_or_else(|| SagaxError::Layout(format!("no layout registered for {:?}", layout_id)))?;

    let prog_ptr = (program as *const BytecodeProgram) as usize;
    let cache_hit = scratch.last_single_prog_ptr == prog_ptr
        && scratch.state.filter_orders.len() == program.num_ops as usize
        && scratch.chunk.columns.len() == projection.len()
        && scratch
            .chunk
            .columns
            .iter()
            .zip(schema[..projection.len()].iter())
            .all(|(col, ty)| &col.data_type == ty)
        && scratch.pred_fids.len() == pred_cols.len()
        && scratch.staged_pred_cols.iter().copied().eq(pred_cols
            .iter()
            .copied()
            .filter(|&c| (c as usize) < projection.len()))
        && scratch
            .pred_fids
            .iter()
            .copied()
            .zip(
                pred_cols
                    .iter()
                    .filter_map(|&c| projection.get(c as usize).copied()),
            )
            .all(|(a, b)| a == b);

    if !cache_hit {
        scratch.last_single_prog_ptr = prog_ptr;
        scratch
            .state
            .reset_for_program(program.num_ops, knobs, NativeHooks::default());
        scratch.staged_pred_cols.clear();
        scratch.pred_fids.clear();
        scratch.pred_fid_schema.clear();
        for &c in pred_cols {
            if let Some(&fid) = projection.get(c as usize) {
                scratch.staged_pred_cols.push(c);
                scratch.pred_fids.push(fid);
                scratch.pred_fid_schema.push(schema[c as usize].clone());
            }
        }
        scratch
            .batch_pred_chunk
            .reset_for_schema(&scratch.pred_fid_schema, 1);
        scratch
            .chunk
            .reset_for_schema(&schema[..projection.len()], 1);
    } else {
        scratch.state.knobs = knobs;
        scratch.state.native = NativeHooks::default();
        scratch.filter_scratch.clear();
        scratch.chunk.arena.reset();
        scratch.chunk.row_count = 0;
    }

    scratch.chunk.row_count = 1;
    scratch.chunk.selection.reset_flat(1);

    let pred_is_direct = scratch.pred_fids.len() == projection.len()
        && scratch
            .staged_pred_cols
            .iter()
            .enumerate()
            .all(|(i, &c)| i == c as usize);

    let entry_slice = std::slice::from_ref(entry);
    if !scratch.pred_fids.is_empty() {
        if pred_is_direct {
            let chunk: &mut DataChunk = &mut scratch.chunk;
            LayoutDecoder::decode_stage_with_scratch(
                spec,
                entry_slice,
                &scratch.pred_fids,
                DecodeTarget::All,
                &mut chunk.columns,
                &mut chunk.arena,
                fallback,
                &mut scratch.decode_scratch,
            )?;
        } else {
            scratch.batch_pred_chunk.reset();
            LayoutDecoder::decode_stage_with_scratch(
                spec,
                entry_slice,
                &scratch.pred_fids,
                DecodeTarget::All,
                &mut scratch.batch_pred_chunk.columns,
                &mut scratch.chunk.arena,
                fallback,
                &mut scratch.decode_scratch,
            )?;
            for (idx, &ci) in scratch.staged_pred_cols.iter().enumerate() {
                core::mem::swap(
                    &mut scratch.chunk.columns[ci as usize],
                    &mut scratch.batch_pred_chunk.columns[idx],
                );
            }
        }
    }

    let mut matched = true;
    for stage in &pipe.stages {
        if let StageOp::Filter {
            op_index,
            predicates,
        } = stage
        {
            let filter_res = eval_filter_stage_with_scratch(
                *op_index,
                predicates,
                &mut scratch.chunk,
                &scratch.params,
                dialect,
                simd,
                &mut scratch.state,
                &mut scratch.filter_scratch,
                &mut scratch.param_tables,
            );
            if let Err(e) = filter_res {
                if !pred_is_direct && !scratch.pred_fids.is_empty() {
                    for (idx, &ci) in scratch.staged_pred_cols.iter().enumerate() {
                        core::mem::swap(
                            &mut scratch.chunk.columns[ci as usize],
                            &mut scratch.batch_pred_chunk.columns[idx],
                        );
                    }
                }
                return Err(e);
            }
            if scratch.chunk.selection.is_empty() {
                matched = false;
                break;
            }
        }
    }

    if !pred_is_direct && !scratch.pred_fids.is_empty() {
        for (idx, &ci) in scratch.staged_pred_cols.iter().enumerate() {
            core::mem::swap(
                &mut scratch.chunk.columns[ci as usize],
                &mut scratch.batch_pred_chunk.columns[idx],
            );
        }
    }

    Ok(Some(matched))
}
