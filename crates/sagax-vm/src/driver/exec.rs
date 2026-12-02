//! Source decoding, sink setup, and pipeline boundary completion for [`PipelineDriver`].

use std::sync::Arc;

use sagax_core::{DataType, FieldId, NullOrder, Result, SagaxError, ScalarValue, SortDir};
use sagax_data::vector::ColumnData;
use sagax_data::{
    ChunkArena, ColumnVector, DataChunk, LayoutDecoder, LayoutId, SelectionVector, StringView,
};

use super::stages::{chunk_to_rows, fill_meta_cols, rows_to_chunk};
use super::{BlockingSinkState, PipeStageWait, PipelineDriver, ResumeInput, RowSink, Step};
use crate::blocking::{
    BoundedTopK, DistinctState, ExternalHashGroupBy, ExternalSort, HashJoinTable, NestJoinState,
};
use crate::bytecode::{PipelineSink, PipelineSource, StageOp};
use crate::interpreter::eval_filter_stage;

impl PipelineDriver {
    pub(super) fn ensure_sink_initialized(&mut self) -> Result<()> {
        if self.active_sink.is_some() {
            return Ok(());
        }
        let sink = self.program.pipelines[self.state.pipeline_idx].sink.clone();
        self.active_sink = match sink {
            PipelineSink::Sort { keys, .. } => {
                let specs: Vec<(SortDir, NullOrder)> =
                    keys.iter().map(|k| (k.dir, k.nulls)).collect();
                Some(BlockingSinkState::Sort(
                    ExternalSort::new(
                        Arc::clone(&self.ledger),
                        Arc::clone(&self.spill),
                        self.soft_spill_budget,
                    ),
                    specs,
                ))
            }
            PipelineSink::TopK {
                keys,
                limit_param,
                offset_param,
                ..
            } => {
                let limit = match self.params[limit_param as usize] {
                    ScalarValue::Int64(v) => v.max(0) as usize,
                    _ => return Err(SagaxError::Execution("TopK limit must be Int64".to_owned())),
                };
                let offset = match self.params[offset_param as usize] {
                    ScalarValue::Int64(v) => v.max(0) as usize,
                    _ => {
                        return Err(SagaxError::Execution(
                            "TopK offset must be Int64".to_owned(),
                        ));
                    }
                };
                let specs: Vec<(SortDir, NullOrder)> =
                    keys.iter().map(|k| (k.dir, k.nulls)).collect();
                Some(BlockingSinkState::TopK(
                    BoundedTopK::new(limit, offset),
                    specs,
                ))
            }
            PipelineSink::Aggregate {
                group_by,
                aggs,
                keep_group_members,
                ..
            } => {
                let kinds = aggs.iter().map(|a| a.kind).collect();
                Some(BlockingSinkState::Aggregate(ExternalHashGroupBy::new(
                    kinds,
                    keep_group_members,
                    group_by.is_empty(),
                    Arc::clone(&self.ledger),
                    Arc::clone(&self.spill),
                    self.soft_spill_budget,
                )))
            }
            PipelineSink::HashJoinBuild { .. } => {
                let width = self.program.pipelines[self.state.pipeline_idx]
                    .output_schema
                    .len();
                Some(BlockingSinkState::HashBuild(HashJoinTable::new(
                    Arc::clone(&self.ledger),
                    width,
                )))
            }
            PipelineSink::NestJoinChild {
                child_sort,
                child_limit_param,
                ..
            } => {
                let limit = child_limit_param
                    .map(|p| match self.params[p as usize] {
                        ScalarValue::Int64(v) if v >= 0 => Ok(v as usize),
                        _ => Err(SagaxError::Execution(
                            "NestJoin child limit must be non-negative Int64".to_owned(),
                        )),
                    })
                    .transpose()?;
                Some(BlockingSinkState::NestChild(
                    NestJoinState::new(),
                    !child_sort.is_empty(),
                    limit,
                ))
            }
            PipelineSink::Distinct { key_cols, .. } => {
                Some(BlockingSinkState::Distinct(DistinctState::new(key_cols)))
            }
            PipelineSink::Emit { .. }
            | PipelineSink::NestJoinParent { .. }
            | PipelineSink::SetOpSide { .. }
            | PipelineSink::RankFusionSide { .. } => None,
        };
        Ok(())
    }

    pub(super) fn finish_current_pipeline(&mut self) -> Result<()> {
        let sink = self.program.pipelines[self.state.pipeline_idx].sink.clone();
        let active = self.active_sink.take();
        match (sink, active) {
            (PipelineSink::Sort { buf_id, .. }, Some(BlockingSinkState::Sort(sorter, _))) => {
                self.buffers[buf_id as usize] = sorter.finish()?;
            }
            (PipelineSink::TopK { buf_id, .. }, Some(BlockingSinkState::TopK(topk, _))) => {
                self.buffers[buf_id as usize] = topk.finish();
            }
            (PipelineSink::Aggregate { buf_id, .. }, Some(BlockingSinkState::Aggregate(agg))) => {
                self.buffers[buf_id as usize] = agg.finish(&*self.dialect)?;
            }
            (
                PipelineSink::HashJoinBuild { table_id, .. },
                Some(BlockingSinkState::HashBuild(mut tbl)),
            ) => {
                tbl.seal();
                self.join_tables[table_id as usize] = Some(tbl);
            }
            (
                PipelineSink::NestJoinChild { nest_id, .. },
                Some(BlockingSinkState::NestChild(mut state, has_sort, limit)),
            ) => {
                state.seal(has_sort, limit);
                self.nest_states[nest_id as usize] = Some(state);
            }
            (PipelineSink::Distinct { buf_id, .. }, Some(BlockingSinkState::Distinct(dist))) => {
                self.buffers[buf_id as usize] = dist.finish();
            }
            (
                PipelineSink::SetOpSide {
                    set_id,
                    buf_id,
                    is_left,
                    kind,
                },
                _,
            ) if !is_left => {
                if let Some(st) = self.set_states[set_id as usize].take() {
                    self.buffers[buf_id as usize] = st.finish(kind);
                }
            }
            (
                PipelineSink::RankFusionSide {
                    rf_id,
                    buf_id,
                    is_left,
                    id_col,
                    score_col,
                    k_param,
                },
                _,
            ) if !is_left => {
                let k = match self.params[k_param as usize] {
                    ScalarValue::Int64(v) => v,
                    _ => 60,
                };
                if let Some(rf) = self.rf_states[rf_id as usize].take() {
                    self.buffers[buf_id as usize] = rf.finish(id_col, score_col, k);
                }
            }
            _ => {}
        }
        self.state.pipeline_idx += 1;
        self.source_eof = false;
        self.page_cursor = 0;
        self.pending_chunks.clear();
        self.limit_seen = 0;
        self.limit_emitted = 0;
        self.wait = PipeStageWait::Idle;
        Ok(())
    }

    pub(super) fn process_source_input(
        &mut self,
        input: ResumeInput<'_>,
        _cursor: u64,
        budget_left: &mut usize,
        sink: &mut dyn RowSink,
    ) -> Result<Option<Step>> {
        let source = self.program.pipelines[self.state.pipeline_idx]
            .source
            .clone();
        let cap = self.state.knobs.chunk_cap.max(1);
        match input {
            ResumeInput::Page(page) => {
                if page.entries.is_empty() {
                    self.source_eof = true;
                    return Ok(None);
                }
                self.state.stats.total_rows_in += page.entries.len() as u64;
                // Process in cache-sized chunks up to `cap`.
                let mut start = 0usize;
                while start < page.entries.len() {
                    let end = (start + cap).min(page.entries.len());
                    let slice = &page.entries[start..end];
                    start = end;

                    let (chunk, next_stage_idx) = self.decode_row_chunk(&source, slice)?;
                    if let Some(step) =
                        self.run_chunk_through_stages(chunk, next_stage_idx, budget_left, sink)?
                    {
                        while start < page.entries.len() {
                            let rem_end = (start + cap).min(page.entries.len());
                            let rem_slice = &page.entries[start..rem_end];
                            start = rem_end;
                            let (rem_chunk, rem_next) =
                                self.decode_row_chunk(&source, rem_slice)?;
                            let rem_rows = chunk_to_rows(&rem_chunk);
                            self.pending_chunks.push_back((rem_rows, rem_next));
                        }
                        return Ok(Some(step));
                    }
                }
                Ok(None)
            }
            ResumeInput::Batch(batch) => {
                if batch.len == 0 {
                    self.source_eof = true;
                    return Ok(None);
                }
                self.state.stats.total_rows_in += batch.len as u64;
                let (projection, schema) = match &source {
                    PipelineSource::Scan {
                        projection, schema, ..
                    } => (projection.clone(), schema.clone()),
                    PipelineSource::IndexScan {
                        key_fields, schema, ..
                    } => (key_fields.clone(), schema.clone()),
                    PipelineSource::KeyLookup {
                        projection, schema, ..
                    } => (projection.clone(), schema.clone()),
                    _ => {
                        return Err(SagaxError::Protocol(
                            "ColumnBatch provided for non-columnar source".to_owned(),
                        ));
                    }
                };
                let mut start = 0usize;
                while start < batch.len {
                    let end = (start + cap).min(batch.len);
                    let mut chunk = DataChunk::with_schema(&schema, end - start);
                    unsafe { batch.load_chunk_range(&projection, start, end, false, &mut chunk)? };
                    start = end;
                    if let Some(step) =
                        self.run_chunk_through_stages(chunk, 0, budget_left, sink)?
                    {
                        while start < batch.len {
                            let rem_end = (start + cap).min(batch.len);
                            let mut rem_chunk = DataChunk::with_schema(&schema, rem_end - start);
                            unsafe {
                                batch.load_chunk_range(
                                    &projection,
                                    start,
                                    rem_end,
                                    false,
                                    &mut rem_chunk,
                                )?
                            };
                            start = rem_end;
                            let rem_rows = chunk_to_rows(&rem_chunk);
                            self.pending_chunks.push_back((rem_rows, 0));
                        }
                        return Ok(Some(step));
                    }
                }
                Ok(None)
            }
            ResumeInput::DecodedRows { rows, eof } => {
                self.source_eof = eof;
                self.state.stats.total_rows_in += rows.len() as u64;
                let schema = source.schema().to_vec();
                let mut start = 0usize;
                while start < rows.len() {
                    let end = (start + cap).min(rows.len());
                    let chunk = rows_to_chunk(&rows[start..end], &schema)?;
                    start = end;
                    if let Some(step) =
                        self.run_chunk_through_stages(chunk, 0, budget_left, sink)?
                    {
                        while start < rows.len() {
                            let rem_end = (start + cap).min(rows.len());
                            let rem_rows = rows[start..rem_end].to_vec();
                            start = rem_end;
                            self.pending_chunks.push_back((rem_rows, 0));
                        }
                        return Ok(Some(step));
                    }
                }
                Ok(None)
            }
            ResumeInput::Keys(pairs) => {
                self.source_eof = true;
                let rows: Vec<Vec<ScalarValue>> = pairs.into_iter().map(|(_, r)| r).collect();
                self.state.stats.total_rows_in += rows.len() as u64;
                let schema = source.schema().to_vec();
                let chunk = rows_to_chunk(&rows, &schema)?;
                self.run_chunk_through_stages(chunk, 0, budget_left, sink)
            }
            ResumeInput::HostColumns(_) => Err(SagaxError::Protocol(
                "unexpected HostColumns for source input".to_owned(),
            )),
        }
    }

    pub(super) fn decode_row_chunk(
        &mut self,
        source: &PipelineSource,
        entries: &[sagax_data::RowEntry<'_>],
    ) -> Result<(DataChunk, usize)> {
        let pipe = &self.program.pipelines[self.state.pipeline_idx];
        match source {
            PipelineSource::Scan {
                collection,
                projection,
                schema,
                pred_cols,
                out_cols,
                include_meta,
                ..
            } => {
                let layout_id = LayoutId::CollectionValue(*collection);
                let spec = self.layouts.get(layout_id).ok_or_else(|| {
                    SagaxError::Layout(format!("no layout registered for {:?}", layout_id))
                })?;
                let mut chunk = DataChunk::with_schema(schema, entries.len());
                chunk.row_count = entries.len();
                chunk.selection.reset_flat(entries.len());
                let fb = self.fallback.as_deref();

                // Staged decode: decode predicate fields first if there is a leading Filter and un-needed output fields!
                if !out_cols.is_empty()
                    && matches!(pipe.stages.first(), Some(StageOp::Filter { .. }))
                {
                    let pred_fids: Vec<FieldId> = pred_cols
                        .iter()
                        .filter_map(|&c| projection.get(c as usize).copied())
                        .collect();
                    let mut pred_vecs: Vec<_> = pred_fids
                        .iter()
                        .map(|fid| {
                            let pos = projection.iter().position(|p| p == fid).unwrap_or(0);
                            sagax_data::ColumnVector::with_capacity(
                                schema[pos].clone(),
                                entries.len(),
                            )
                        })
                        .collect();
                    LayoutDecoder::decode_stage(
                        spec,
                        entries,
                        &pred_fids,
                        None,
                        &mut pred_vecs,
                        &mut chunk.arena,
                        fb,
                    )?;
                    for (&col_idx, vec) in pred_cols.iter().zip(pred_vecs) {
                        chunk.columns[col_idx as usize] = vec;
                    }
                    let StageOp::Filter {
                        op_index,
                        predicates,
                    } = &pipe.stages[0]
                    else {
                        unreachable!();
                    };
                    eval_filter_stage(
                        *op_index,
                        predicates,
                        &mut chunk,
                        &self.params,
                        &*self.dialect,
                        &self.simd,
                        &mut self.state,
                    )?;

                    // Stage 2: decode remaining output fields ONLY for surviving rows!
                    let out_fids: Vec<FieldId> = out_cols
                        .iter()
                        .filter_map(|&c| projection.get(c as usize).copied())
                        .collect();
                    let mut out_vecs: Vec<_> = out_fids
                        .iter()
                        .map(|fid| {
                            let pos = projection.iter().position(|p| p == fid).unwrap_or(0);
                            sagax_data::ColumnVector::with_capacity(
                                schema[pos].clone(),
                                chunk.selection.len(),
                            )
                        })
                        .collect();
                    LayoutDecoder::decode_stage(
                        spec,
                        entries,
                        &out_fids,
                        Some(&chunk.selection),
                        &mut out_vecs,
                        &mut chunk.arena,
                        fb,
                    )?;
                    // Align surviving decoded columns into full row-indexed chunk slots without converting through ScalarValue.
                    for (&col_idx, dense_vec) in out_cols.iter().zip(out_vecs) {
                        chunk.columns[col_idx as usize] = scatter_dense_col(
                            &dense_vec,
                            &chunk.selection,
                            entries.len(),
                            schema[col_idx as usize].clone(),
                            &mut chunk.arena,
                        )?;
                    }
                    if *include_meta {
                        fill_meta_cols(&mut chunk, projection.len(), entries)?;
                    }
                    return Ok((chunk, 1));
                }

                // Single-stage decode when all columns are predicate columns or no Filter leads.
                let mut doc_vecs = sagax_data::layout::allocate_vectors_for_fields(
                    spec,
                    projection,
                    entries.len(),
                )?;
                LayoutDecoder::decode_stage(
                    spec,
                    entries,
                    projection,
                    None,
                    &mut doc_vecs,
                    &mut chunk.arena,
                    fb,
                )?;
                for (i, vec) in doc_vecs.into_iter().enumerate() {
                    chunk.columns[i] = vec;
                }
                if *include_meta {
                    fill_meta_cols(&mut chunk, projection.len(), entries)?;
                }
                Ok((chunk, 0))
            }
            PipelineSource::IndexScan {
                index,
                key_fields,
                schema,
                ..
            } => {
                let layout_id = LayoutId::IndexKey(*index);
                let spec = self.layouts.get(layout_id).ok_or_else(|| {
                    SagaxError::Layout(format!("no layout registered for {:?}", layout_id))
                })?;
                let mut chunk = DataChunk::with_schema(schema, entries.len());
                chunk.row_count = entries.len();
                chunk.selection.reset_flat(entries.len());
                LayoutDecoder::decode_stage(
                    spec,
                    entries,
                    key_fields,
                    None,
                    &mut chunk.columns,
                    &mut chunk.arena,
                    self.fallback.as_deref(),
                )?;
                Ok((chunk, 0))
            }
            _ => Err(SagaxError::Protocol(
                "RowPage provided for non-row-layout source".to_owned(),
            )),
        }
    }
}

fn scatter_slice<T: Copy>(
    src: &[T],
    dense_valid: &sagax_data::ValidityBitmap,
    selection: &SelectionVector,
    dst: &mut Vec<T>,
    full_valid: &mut sagax_data::ValidityBitmap,
    row_count: usize,
    fill: T,
) {
    dst.resize(row_count, fill);
    *full_valid = sagax_data::ValidityBitmap::new_all_null(row_count);
    let sel_len = selection.len();
    for (pos, &val) in src.iter().enumerate().take(sel_len) {
        let r = selection.get(pos) as usize;
        if dense_valid.is_valid(pos) {
            dst[r] = val;
            full_valid.set(r, true);
        }
    }
}

fn scatter_dense_col(
    dense: &ColumnVector,
    selection: &SelectionVector,
    row_count: usize,
    data_type: DataType,
    arena: &mut ChunkArena,
) -> Result<ColumnVector> {
    let mut full = ColumnVector::with_capacity(data_type, row_count);
    let sel_len = selection.len();
    match &dense.data {
        ColumnData::Bool(src) => {
            let ColumnData::Bool(dst) = &mut full.data else {
                unreachable!();
            };
            scatter_slice(
                src,
                &dense.validity,
                selection,
                dst,
                &mut full.validity,
                row_count,
                0,
            );
            Ok(full)
        }
        ColumnData::Int64(src) | ColumnData::Timestamp(src) => match &mut full.data {
            ColumnData::Int64(dst) | ColumnData::Timestamp(dst) => {
                scatter_slice(
                    src,
                    &dense.validity,
                    selection,
                    dst,
                    &mut full.validity,
                    row_count,
                    0,
                );
                Ok(full)
            }
            _ => unreachable!(),
        },
        ColumnData::Float64(src) => {
            let ColumnData::Float64(dst) = &mut full.data else {
                unreachable!();
            };
            scatter_slice(
                src,
                &dense.validity,
                selection,
                dst,
                &mut full.validity,
                row_count,
                0.0,
            );
            Ok(full)
        }
        ColumnData::String(src) | ColumnData::Bytes(src) => {
            let empty_view = StringView::default();
            match &mut full.data {
                ColumnData::String(dst) | ColumnData::Bytes(dst) => {
                    scatter_slice(
                        src,
                        &dense.validity,
                        selection,
                        dst,
                        &mut full.validity,
                        row_count,
                        empty_view,
                    );
                    Ok(full)
                }
                _ => unreachable!(),
            }
        }
        _ => {
            let mut sel_pos = 0usize;
            for r in 0..row_count {
                if sel_pos < sel_len && selection.get(sel_pos) as usize == r {
                    let sv = unsafe { dense.get_scalar(sel_pos) };
                    full.push_scalar(&sv, arena)?;
                    sel_pos += 1;
                } else {
                    full.push_null();
                }
            }
            Ok(full)
        }
    }
}
