//! Zero-allocation single-document filter evaluator reusing [`DriverScratch`] in place.

use sagax_core::{Dialect, ParamValue, Result, SagaxError};
use sagax_data::native::KernelClass;
use sagax_data::{ColumnData, FallbackDecoder, LayoutId, LayoutRegistry, RowEntry};
use sagax_simd::SimdTable;

use super::row_program::input_form;
use super::sinks::fill_meta_cols;
use super::{AccessGateMode, AccessMaskRequest, DriverScratch};
use crate::bytecode::{BytecodeProgram, PipelineSink, PipelineSource, RegInst, StageOp};
use crate::interpreter::eval_filter_stage_with_scratch;
use crate::state::{ExecutionKnobs, StageTable};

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
/// [`RowEntry`] without constructing a [`super::PipelineDriver`] or cloning `Arc` handles, in the
/// interpreter.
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
    scratch: &mut DriverScratch<'_>,
) -> Result<Option<bool>> {
    eval_single_row_filter_with(
        program,
        params,
        entry,
        dialect,
        layouts,
        fallback,
        simd,
        knobs,
        scratch,
        &mut |table| {
            table.unload();
            Ok(())
        },
    )
}

/// As [`eval_single_row_filter`], with `fill` loading the native stages of the plan into the
/// scratch's stage table at the start of every call (the table holds nothing from an earlier
/// call, whose plan may differ). A plan whose decode has a generated walk for one row runs it.
#[allow(clippy::too_many_arguments)]
pub fn eval_single_row_filter_with(
    program: &BytecodeProgram,
    params: &[ParamValue<'_>],
    entry: &RowEntry<'_>,
    dialect: &dyn Dialect,
    layouts: &LayoutRegistry,
    fallback: Option<&dyn FallbackDecoder>,
    simd: &SimdTable,
    knobs: ExecutionKnobs,
    scratch: &mut DriverScratch<'_>,
    fill: &mut dyn FnMut(&mut StageTable) -> Result<()>,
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
    for (i, (p, expected)) in params.iter().zip(program.param_types.iter()).enumerate() {
        if !p.matches_type(expected) {
            return Err(SagaxError::ParamMismatch {
                slot: i as u16,
                reason: format!("expected {expected:?}"),
            });
        }
    }
    scratch.param_cache.reset(params.len());
    // vertexia: the tables index the borrowed arguments, and a host may pass different contents at
    // the same address and length between calls, so the tables are rebuilt per call. A handle that
    // borrows the arguments for many documents would let them be reused across calls.
    scratch.param_tables.clear();

    let pipe = &program.pipelines[0];
    let PipelineSource::Scan {
        collection,
        projection,
        schema,
        pred_cols,
        out_cols,
        ..
    } = &pipe.source
    else {
        return Ok(None);
    };

    let layout_id = LayoutId::CollectionValue(*collection);
    let spec = layouts
        .get(layout_id)
        .ok_or_else(|| SagaxError::Layout(format!("no layout registered for {:?}", layout_id)))?;

    // The stages of this plan, loaded for this call. The decode of a leading filter runs a
    // generated walk when the table has one for the first stage's operator; the walk was built for
    // the program of a run, which decodes the output columns as its second stage, so the program
    // is built in that form while the walk runs and in the predicate-only form otherwise.
    fill(&mut scratch.state.native)?;
    let decode_op = program.decode_key(0).unwrap_or(u16::MAX);
    let form = input_form(&pipe.source, layouts);
    let leading_filter = matches!(pipe.stages.first(), Some(StageOp::Filter { .. }));
    let out_has_fields = out_cols.iter().any(|&c| usize::from(c) < projection.len());
    let walk = leading_filter
        && out_has_fields
        && scratch
            .state
            .native
            .callable(decode_op, KernelClass::LayoutWalk, form, 1)
            .is_some();
    let prog_out: &[u16] = if walk { out_cols } else { &[] };

    let prog_ptr = (program as *const BytecodeProgram) as usize;
    let digest = layouts.digest();
    let cache_hit = scratch.last_single_prog_ptr == prog_ptr
        && scratch.state.filter_orders.len() == program.num_ops as usize
        && scratch.chunk.columns.len() == projection.len()
        && scratch
            .chunk
            .columns
            .iter()
            .zip(schema[..projection.len()].iter())
            .all(|(col, ty)| &col.data_type == ty)
        && scratch
            .single_program
            .matches_scan(digest, projection, pred_cols, prog_out);

    if !cache_hit {
        scratch.last_single_prog_ptr = prog_ptr;
        scratch.state.reset_ops(program.num_ops, knobs);
        scratch
            .chunk
            .reset_for_schema(&schema[..projection.len()], 1);
        scratch.single_program.invalidate();
        scratch.single_program.ensure_scan(
            spec,
            digest,
            projection,
            &scratch.chunk.columns,
            pred_cols,
            prog_out,
        )?;
    } else {
        scratch.state.knobs = knobs;
        scratch.filter_scratch.clear();
        scratch.chunk.arena.reset();
        scratch.chunk.row_count = 0;
    }

    scratch.chunk.row_count = 1;
    scratch.chunk.selection.reset_flat(1);

    if scratch.single_program.has_slots() {
        let native = scratch
            .state
            .native
            .walk(decode_op, form, scratch.single_program.main_slots(), 1)
            .filter(|_| walk && !scratch.single_program.is_split());
        scratch.state.stats.native_calls += u64::from(native.is_some());
        scratch.single_program.first_stage(
            std::slice::from_ref(entry),
            &mut scratch.chunk,
            false,
            fallback,
            &mut scratch.row_table,
            &mut scratch.decode_scratch,
            &mut scratch.col_perm,
            native.as_ref(),
        )?;
    }

    let mut matched = true;
    for stage in &pipe.stages {
        if let StageOp::Filter {
            op_index,
            predicates,
        } = stage
        {
            scratch.state.native.note_filter_interpreted(*op_index, 1);
            eval_filter_stage_with_scratch(
                *op_index,
                predicates,
                &mut scratch.chunk,
                scratch.param_cache.args(params),
                dialect,
                simd,
                &mut scratch.state,
                &mut scratch.filter_scratch,
                &mut scratch.param_tables,
            )?;
            if scratch.chunk.selection.is_empty() {
                matched = false;
                break;
            }
        }
    }

    Ok(Some(matched))
}

fn supports_single_row_access_fast_path(program: &BytecodeProgram) -> bool {
    let [pipe] = program.pipelines.as_slice() else {
        return false;
    };
    if !matches!(&pipe.source, PipelineSource::Scan { .. }) {
        return false;
    }
    if !matches!(pipe.sink, PipelineSink::Emit { .. }) || pipe.stages.is_empty() {
        return false;
    }
    let mut seen_project = false;
    for stage in &pipe.stages {
        match stage {
            StageOp::Filter { .. } | StageOp::AccessGate { .. } => {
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

/// Evaluate a flat `Scan -> (Filter | AccessGate)* -> LoadCol-Project* -> Emit` bytecode program
/// against a single [`RowEntry`] using [`DriverScratch`] directly without constructing a
/// [`super::PipelineDriver`].
///
/// Returns `Ok(None)` when the program shape requires the full resumable [`super::PipelineDriver`].
#[allow(clippy::too_many_arguments)]
pub fn eval_single_row_filter_with_access<F>(
    program: &BytecodeProgram,
    params: &[ParamValue<'_>],
    entry: &RowEntry<'_>,
    mode: AccessGateMode,
    mut allow: F,
    dialect: &dyn Dialect,
    layouts: &LayoutRegistry,
    fallback: Option<&dyn FallbackDecoder>,
    simd: &SimdTable,
    knobs: ExecutionKnobs,
    scratch: &mut DriverScratch<'_>,
    fill: &mut dyn FnMut(&mut StageTable) -> Result<()>,
) -> Result<Option<bool>>
where
    F: FnMut(AccessMaskRequest, u64) -> Result<bool>,
{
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
    for (i, (p, expected)) in params.iter().zip(program.param_types.iter()).enumerate() {
        if !p.matches_type(expected) {
            return Err(SagaxError::ParamMismatch {
                slot: i as u16,
                reason: format!("expected {expected:?}"),
            });
        }
    }
    if mode == AccessGateMode::DenyAll {
        return Ok(Some(false));
    }
    if !supports_single_row_access_fast_path(program) {
        return Ok(None);
    }

    scratch.param_cache.reset(params.len());
    scratch.param_tables.clear();

    let pipe = &program.pipelines[0];
    let PipelineSource::Scan {
        collection,
        projection,
        schema,
        include_meta,
        ..
    } = &pipe.source
    else {
        return Ok(None);
    };

    let layout_id = LayoutId::CollectionValue(*collection);
    let spec = layouts
        .get(layout_id)
        .ok_or_else(|| SagaxError::Layout(format!("no layout registered for {:?}", layout_id)))?;

    fill(&mut scratch.state.native)?;
    let decode_op = program.decode_key(0).unwrap_or(u16::MAX);
    let form = input_form(&pipe.source, layouts);

    let prog_ptr = (program as *const BytecodeProgram) as usize;
    let digest = layouts.digest();
    let expected_cols = if *include_meta {
        schema.len()
    } else {
        projection.len()
    };
    let chunk_schema = &schema[..expected_cols];
    let cache_hit = scratch.last_single_prog_ptr == prog_ptr
        && scratch.state.filter_orders.len() == program.num_ops as usize
        && scratch.chunk.columns.len() == expected_cols
        && scratch
            .chunk
            .columns
            .iter()
            .zip(chunk_schema.iter())
            .all(|(col, ty)| &col.data_type == ty)
        && scratch.single_program.matches_identity(digest, projection);

    if !cache_hit {
        scratch.last_single_prog_ptr = prog_ptr;
        scratch.state.reset_ops(program.num_ops, knobs);
        scratch.chunk.reset_for_schema(chunk_schema, 1);
        scratch.single_program.invalidate();
        scratch
            .single_program
            .ensure_identity(spec, digest, projection)?;
    } else {
        scratch.state.knobs = knobs;
        scratch.filter_scratch.clear();
        scratch.chunk.arena.reset();
        scratch.chunk.row_count = 0;
    }

    scratch.chunk.row_count = 1;
    scratch.chunk.selection.reset_flat(1);

    let entry_slice = core::slice::from_ref(entry);
    if scratch.single_program.has_slots() {
        let native =
            scratch
                .state
                .native
                .walk(decode_op, form, scratch.single_program.main_slots(), 1);
        scratch.state.stats.native_calls += u64::from(native.is_some());
        scratch.single_program.first_stage(
            entry_slice,
            &mut scratch.chunk,
            false,
            fallback,
            &mut scratch.row_table,
            &mut scratch.decode_scratch,
            &mut scratch.col_perm,
            native.as_ref(),
        )?;
    }

    let mut meta_filled = false;
    let mut matched = true;
    for stage in &pipe.stages {
        match stage {
            StageOp::Filter {
                op_index,
                predicates,
            } => {
                if *include_meta && !meta_filled {
                    fill_meta_cols(&mut scratch.chunk, projection.len(), entry_slice)?;
                    meta_filled = true;
                }
                scratch.state.native.note_filter_interpreted(*op_index, 1);
                eval_filter_stage_with_scratch(
                    *op_index,
                    predicates,
                    &mut scratch.chunk,
                    scratch.param_cache.args(params),
                    dialect,
                    simd,
                    &mut scratch.state,
                    &mut scratch.filter_scratch,
                    &mut scratch.param_tables,
                )?;
                if scratch.chunk.selection.is_empty() {
                    matched = false;
                    break;
                }
            }
            StageOp::AccessGate { op_index, id_col } => {
                if mode == AccessGateMode::AllowAll {
                    continue;
                }
                let col_idx = *id_col as usize;
                let id_val = if *include_meta && col_idx == projection.len() + 2 {
                    Some(entry.version)
                } else {
                    if *include_meta && !meta_filled && col_idx >= projection.len() {
                        fill_meta_cols(&mut scratch.chunk, projection.len(), entry_slice)?;
                        meta_filled = true;
                    }
                    let col = scratch.chunk.columns.get(col_idx).ok_or_else(|| {
                        SagaxError::Execution(format!("AccessGate id_col {id_col} out of range"))
                    })?;
                    let ColumnData::Int64(vals) = &col.data else {
                        return Err(SagaxError::Execution(format!(
                            "AccessGate id_col {id_col} is not Int64"
                        )));
                    };
                    if col.validity.is_valid(0) {
                        Some(vals[0] as u64)
                    } else {
                        None
                    }
                };
                let Some(id) = id_val else {
                    matched = false;
                    break;
                };
                let req = AccessMaskRequest {
                    pipeline_idx: 0,
                    op_index: *op_index,
                    id_col: *id_col,
                    row_count: 1,
                };
                if !allow(req, id)? {
                    matched = false;
                    break;
                }
            }
            StageOp::Project { .. } => {}
            _ => return Ok(None),
        }
    }

    Ok(Some(matched))
}
