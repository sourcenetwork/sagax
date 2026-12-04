//! Source page/batch decoding, fallback counting, and `IndexScan` key fetching.

use sagax_core::{DataType, Result, SagaxError, ScalarValue};
use sagax_data::layout::{LayoutEncoding, NoFallbackDecoder};
use sagax_data::vector::ColumnData;
use sagax_data::{DecodeTarget, FallbackDecoder, LayoutDecoder, LayoutId, RowEntry, RowPage};

use super::cursor::{HeldChunk, HeldSource, InputCursor, InputId};
use super::place::place_dense_col;
use super::pools::Slot;
use super::sinks::{chunk_to_rows, fill_chunk_from_rows, fill_meta_cols};
use super::stages::emit_shape;
use super::{DriverCore, KeysRequest, PipeStageWait, ResumeInput, RowSink, Step};
use crate::bytecode::{BytecodeProgram, PipelineSource, StageOp};
use crate::interpreter::eval_filter_stage_with_scratch;

impl DriverCore<'_> {
    pub(super) fn process_source_input(
        &mut self,
        prog: &BytecodeProgram,
        input: ResumeInput<'_>,
        fresh: bool,
        budget_left: &mut usize,
        sink: &mut dyn RowSink,
    ) -> Result<Option<Step>> {
        let pipe_idx = self.scratch.state.pipeline_idx;
        let source = &prog.pipelines[pipe_idx].source;
        let cap = self.scratch.state.knobs.chunk_cap.max(1);
        let stop_after = self.scan_stop_bound(prog);

        match input {
            ResumeInput::Page(page) => {
                self.process_page(prog, page, fresh, stop_after, budget_left, sink)
            }
            ResumeInput::Batch(batch) => {
                self.process_batch(prog, batch, fresh, stop_after, budget_left, sink)
            }
            ResumeInput::DecodedRows { rows, eof } => {
                if eof {
                    self.source_eof = true;
                }
                let max_take = stop_after
                    .map_or(rows.len(), |s| s.saturating_sub(self.scan_rows_seen))
                    .min(rows.len());
                self.scan_rows_seen += max_take;
                if let Some(s) = stop_after
                    && self.scan_rows_seen >= s
                {
                    self.source_eof = true;
                }
                let rows = &rows[..max_take];
                self.scratch.state.stats.total_rows_in += rows.len() as u64;
                if let PipelineSource::IndexScan {
                    fetch_docs: true,
                    collection,
                    key_fields,
                    schema,
                    ..
                } = source
                {
                    let rows: Vec<ScalarValue> = rows
                        .iter()
                        .map(|r| r.first().cloned().unwrap_or(ScalarValue::Null))
                        .collect();
                    self.scratch.wait = PipeStageWait::WaitingIndexDocs {
                        schema: schema.clone(),
                        requested_keys: rows.clone(),
                    };
                    self.scratch.state.stats.steps_requested += 1;
                    return Ok(Some(Step::NeedKeys(KeysRequest {
                        collection: *collection,
                        keys: rows,
                        projection: key_fields.clone(),
                    })));
                }
                if rows.is_empty() {
                    return Ok(None);
                }
                let schema = source.schema().to_vec();
                let mut start = 0usize;
                let mut stopped = None;
                while start < rows.len() {
                    if *budget_left == 0 {
                        stopped = Some(Step::Yield);
                        break;
                    }
                    let end = (start + cap).min(rows.len());
                    *budget_left = budget_left.saturating_sub(end - start);
                    fill_chunk_from_rows(
                        self.scratch.pools.chunk(pipe_idx, Slot::Source),
                        &rows[start..end],
                        &schema,
                    )?;
                    start = end;
                    if let Some(step) =
                        self.run_chunk_through_stages(prog, Slot::Source, 0, false, sink)?
                    {
                        stopped = Some(step);
                        break;
                    }
                }
                let Some(step) = stopped else {
                    return Ok(None);
                };
                while start < rows.len() {
                    let rem_end = (start + cap).min(rows.len());
                    let rem_rows = rows[start..rem_end].to_vec();
                    start = rem_end;
                    self.pending_chunks.push_back((rem_rows, 0));
                }
                Ok(Some(step))
            }
            ResumeInput::Keys(pairs) => {
                self.source_eof = true;
                let rows: Vec<Vec<ScalarValue>> = pairs.into_iter().map(|(_, r)| r).collect();
                self.scratch.state.stats.total_rows_in += rows.len() as u64;
                *budget_left = budget_left.saturating_sub(rows.len());
                let schema = source.schema().to_vec();
                fill_chunk_from_rows(
                    self.scratch.pools.chunk(pipe_idx, Slot::Source),
                    &rows,
                    &schema,
                )?;
                self.run_chunk_through_stages(prog, Slot::Source, 0, false, sink)
            }
            ResumeInput::HostColumns(_) => Err(SagaxError::Protocol(
                "unexpected HostColumns for source input".to_owned(),
            )),
        }
    }

    /// Open the cursor on a delivered page or batch of `len` rows: the rows to admit stop at the
    /// scan bound, and an empty input ends the source.
    fn open_cursor(&mut self, id: InputId, len: usize, stop_after: Option<usize>) {
        if len == 0 || stop_after.is_some_and(|s| self.scan_rows_seen >= s) {
            self.source_eof = true;
        }
        let end = stop_after
            .map_or(len, |s| s.saturating_sub(self.scan_rows_seen))
            .min(len);
        self.scratch.state.stats.total_rows_in += end as u64;
        self.cursor = Some(InputCursor {
            id,
            end,
            next_row: 0,
            held: None,
        });
    }

    /// Emit the rest of the chunk a sink stop left in its slot. Returns the step when the sink
    /// stops again inside it.
    fn emit_held(
        &mut self,
        prog: &BytecodeProgram,
        sink: &mut dyn RowSink,
    ) -> Result<Option<Step>> {
        let Some(held) = self.cursor.as_mut().and_then(|c| c.held.take()) else {
            return Ok(None);
        };
        let pipe_idx = self.scratch.state.pipeline_idx;
        let pipe = &prog.pipelines[pipe_idx];
        let shape = emit_shape(pipe)
            .filter(|_| held.next_stage == pipe.stages.len() && held.start < held.end);
        let Some(shape) = shape else {
            return Err(SagaxError::Execution(
                "a held chunk does not belong to the current pipeline".to_owned(),
            ));
        };
        let step = self.emit_rows_from(held.slot, held.emit_pos, shape, true, sink)?;
        if step.is_some()
            && let Some(p) = self.pending_hold.take()
            && let Some(c) = self.cursor.as_mut()
        {
            c.held = Some(HeldChunk {
                emit_pos: p.emit_pos,
                ..held
            });
        }
        Ok(step)
    }

    fn process_page(
        &mut self,
        prog: &BytecodeProgram,
        page: RowPage<'_>,
        fresh: bool,
        stop_after: Option<usize>,
        budget_left: &mut usize,
        sink: &mut dyn RowSink,
    ) -> Result<Option<Step>> {
        let pipe_idx = self.scratch.state.pipeline_idx;
        let source = &prog.pipelines[pipe_idx].source;
        let stages = prog.pipelines[pipe_idx].stages.len();
        let cap = self.scratch.state.knobs.chunk_cap.max(1);
        if fresh {
            self.open_cursor(InputId::page(&page), page.entries.len(), stop_after);
        }
        self.pending_hold = None;
        if let Some(step) = self.emit_held(prog, sink)? {
            return Ok(Some(step));
        }
        let mismatch = || {
            SagaxError::Protocol(
                "resume was given a different page before the current one was finished".to_owned(),
            )
        };
        if let PipelineSource::IndexScan {
            fetch_docs: true,
            collection,
            key_fields,
            schema,
            ..
        } = source
        {
            // The documents are fetched for the whole page at once: it is one chunk.
            let Some((start, end)) = self.admit_chunk(usize::MAX, stop_after, budget_left) else {
                return Ok(self.yield_if_open());
            };
            let entries = page.entries.get(start..end).ok_or_else(mismatch)?;
            let rows = self.decode_page_as_rows(prog, source, entries)?;
            let keys: Vec<ScalarValue> = rows
                .iter()
                .map(|r| r.first().cloned().unwrap_or(ScalarValue::Null))
                .collect();
            self.scratch.wait = PipeStageWait::WaitingIndexDocs {
                schema: schema.clone(),
                requested_keys: keys.clone(),
            };
            self.scratch.state.stats.steps_requested += 1;
            return Ok(Some(Step::NeedKeys(KeysRequest {
                collection: *collection,
                keys,
                projection: key_fields.clone(),
            })));
        }

        while let Some((start, end)) = self.admit_chunk(cap, stop_after, budget_left) {
            let slice = page.entries.get(start..end).ok_or_else(mismatch)?;
            let next_stage_idx = self.decode_row_chunk_into_scratch(prog, source, slice)?;
            if let Some(step) =
                self.run_chunk_through_stages(prog, Slot::Source, next_stage_idx, true, sink)?
            {
                self.hold_stopped_chunk(start, end, stages, HeldSource::Page(slice));
                return Ok(Some(step));
            }
        }
        Ok(self.yield_if_open())
    }

    fn process_batch(
        &mut self,
        prog: &BytecodeProgram,
        batch: sagax_data::ColumnBatch<'_>,
        fresh: bool,
        stop_after: Option<usize>,
        budget_left: &mut usize,
        sink: &mut dyn RowSink,
    ) -> Result<Option<Step>> {
        let pipe_idx = self.scratch.state.pipeline_idx;
        let source = &prog.pipelines[pipe_idx].source;
        let stages = prog.pipelines[pipe_idx].stages.len();
        let cap = self.scratch.state.knobs.chunk_cap.max(1);
        if fresh {
            self.open_cursor(InputId::batch(&batch), batch.len, stop_after);
        }
        self.pending_hold = None;
        if let Some(step) = self.emit_held(prog, sink)? {
            return Ok(Some(step));
        }

        let can_staged = matches!(
            source,
            PipelineSource::Scan {
                out_cols,
                pred_cols,
                projection,
                include_meta: false,
                ..
            } if !out_cols.is_empty()
                && matches!(
                    prog.pipelines[pipe_idx].stages.first(),
                    Some(StageOp::Filter { .. })
                )
                && pred_cols.iter().all(|&c| (c as usize) < projection.len())
                && out_cols.iter().all(|&c| (c as usize) < projection.len())
        );
        if can_staged {
            return self.process_staged_batch(prog, batch, cap, stop_after, budget_left, sink);
        }

        let (projection, schema) = match source {
            PipelineSource::Scan {
                projection, schema, ..
            } => (projection.as_slice(), schema.as_slice()),
            PipelineSource::IndexScan {
                key_fields, schema, ..
            } => (key_fields.as_slice(), schema.as_slice()),
            PipelineSource::KeyLookup {
                projection, schema, ..
            } => (projection.as_slice(), schema.as_slice()),
            _ => {
                return Err(SagaxError::Protocol(
                    "ColumnBatch provided for non-columnar source".to_owned(),
                ));
            }
        };
        while let Some((start, end)) = self.admit_chunk(cap, stop_after, budget_left) {
            let source_chunk = self.scratch.pools.chunk(pipe_idx, Slot::Source);
            source_chunk.reset_for_schema(schema, end - start);
            unsafe { batch.load_chunk_range(projection, start, end, false, source_chunk)? };
            if let Some(step) = self.run_chunk_through_stages(prog, Slot::Source, 0, true, sink)? {
                self.hold_stopped_chunk(start, end, stages, HeldSource::Batch(&batch));
                return Ok(Some(step));
            }
        }
        Ok(self.yield_if_open())
    }

    fn process_staged_batch(
        &mut self,
        prog: &BytecodeProgram,
        batch: sagax_data::ColumnBatch<'_>,
        cap: usize,
        stop_after: Option<usize>,
        budget_left: &mut usize,
        sink: &mut dyn RowSink,
    ) -> Result<Option<Step>> {
        let pipe_idx = self.scratch.state.pipeline_idx;
        let PipelineSource::Scan {
            projection,
            schema,
            pred_cols,
            out_cols,
            ..
        } = &prog.pipelines[pipe_idx].source
        else {
            return Err(SagaxError::Execution(
                "staged batch requires a Scan source".to_owned(),
            ));
        };
        let stages = prog.pipelines[pipe_idx].stages.len();

        self.scratch.pred_fids.clear();
        self.scratch.pred_fids.extend(
            pred_cols
                .iter()
                .filter_map(|&c| projection.get(c as usize).copied()),
        );
        self.scratch.pred_fid_schema.clear();
        self.scratch
            .pred_fid_schema
            .extend(pred_cols.iter().map(|&c| schema[c as usize].clone()));
        self.scratch.out_fids.clear();
        self.scratch.out_fids.extend(
            out_cols
                .iter()
                .filter_map(|&c| projection.get(c as usize).copied()),
        );
        self.scratch.out_fid_schema.clear();
        self.scratch
            .out_fid_schema
            .extend(out_cols.iter().map(|&c| schema[c as usize].clone()));

        let (op_index, predicates) = match &prog.pipelines[pipe_idx].stages[0] {
            StageOp::Filter {
                op_index,
                predicates,
            } => (*op_index, predicates.as_slice()),
            _ => {
                return Err(SagaxError::Execution(
                    "staged batch requires a leading Filter stage".to_owned(),
                ));
            }
        };

        while let Some((start, end)) = self.admit_chunk(cap, stop_after, budget_left) {
            let chunk = self.scratch.pools.chunk(pipe_idx, Slot::Source);
            chunk.reset_for_schema(schema, end - start);
            chunk.row_count = end - start;
            chunk.selection.reset_flat(end - start);
            self.scratch
                .batch_pred_chunk
                .reset_for_schema(&self.scratch.pred_fid_schema, end - start);
            unsafe {
                batch.load_chunk_range(
                    &self.scratch.pred_fids,
                    start,
                    end,
                    false,
                    &mut self.scratch.batch_pred_chunk,
                )?
            };
            for (idx, &ci) in pred_cols.iter().enumerate() {
                core::mem::swap(
                    &mut chunk.columns[ci as usize],
                    &mut self.scratch.batch_pred_chunk.columns[idx],
                );
            }
            eval_filter_stage_with_scratch(
                op_index,
                predicates,
                chunk,
                self.scratch.param_cache.args(self.params),
                &*self.dialect,
                &self.scratch.simd,
                &mut self.scratch.state,
                &mut self.scratch.filter_scratch,
                &mut self.scratch.param_tables,
            )?;

            if !chunk.selection.is_empty() {
                chunk
                    .selection
                    .materialize_into(&mut self.scratch.filter_scratch.indices);
                self.scratch.batch_out_chunk.reset_for_schema(
                    &self.scratch.out_fid_schema,
                    self.scratch.filter_scratch.indices.len(),
                );
                unsafe {
                    batch.load_selected_range(
                        &self.scratch.out_fids,
                        start,
                        end,
                        &self.scratch.filter_scratch.indices,
                        false,
                        &mut self.scratch.batch_out_chunk,
                    )?
                };
                for (idx, &ci) in out_cols.iter().enumerate() {
                    place_dense_col(
                        &self.scratch.batch_out_chunk.columns[idx],
                        &chunk.selection,
                        end - start,
                        schema[ci as usize].clone(),
                        &mut chunk.arena,
                        &mut chunk.columns[ci as usize],
                    )?;
                }
            }
            if let Some(step) = self.run_chunk_through_stages(prog, Slot::Source, 1, true, sink)? {
                self.hold_stopped_chunk(start, end, stages, HeldSource::Batch(&batch));
                return Ok(Some(step));
            }
        }
        Ok(self.yield_if_open())
    }

    fn decode_page_as_rows(
        &mut self,
        prog: &BytecodeProgram,
        source: &PipelineSource,
        entries: &[RowEntry<'_>],
    ) -> Result<Vec<Vec<ScalarValue>>> {
        let _ = self.decode_row_chunk_into_scratch(prog, source, entries)?;
        let pipe_idx = self.scratch.state.pipeline_idx;
        Ok(chunk_to_rows(
            self.scratch.pools.chunk(pipe_idx, Slot::Source),
        ))
    }

    pub(super) fn decode_row_chunk_into_scratch(
        &mut self,
        prog: &BytecodeProgram,
        source: &PipelineSource,
        entries: &[RowEntry<'_>],
    ) -> Result<usize> {
        let pipe_idx = self.scratch.state.pipeline_idx;
        let has_leading_filter = matches!(
            prog.pipelines[pipe_idx].stages.first(),
            Some(StageOp::Filter { .. })
        );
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
                self.scratch
                    .pools
                    .chunk(pipe_idx, Slot::Source)
                    .reset_for_schema(schema, entries.len());
                self.scratch.pools.chunk(pipe_idx, Slot::Source).row_count = entries.len();
                self.scratch
                    .pools
                    .chunk(pipe_idx, Slot::Source)
                    .selection
                    .reset_flat(entries.len());

                let pred_has_meta = pred_cols.iter().any(|&c| (c as usize) >= projection.len());
                let out_has_fields = out_cols.iter().any(|&c| (c as usize) < projection.len());

                if out_has_fields && has_leading_filter {
                    let fb: &dyn FallbackDecoder =
                        self.fallback.as_deref().unwrap_or(&NoFallbackDecoder);
                    let fb_before = self.scratch.decode_scratch.fallback_rows();
                    self.scratch.staged_pred_cols.clear();
                    self.scratch.pred_fids.clear();
                    self.scratch.pred_fid_schema.clear();
                    for &c in pred_cols {
                        if let Some(&fid) = projection.get(c as usize) {
                            self.scratch.staged_pred_cols.push(c);
                            self.scratch.pred_fids.push(fid);
                            self.scratch
                                .pred_fid_schema
                                .push(schema[c as usize].clone());
                        }
                    }

                    self.scratch
                        .batch_pred_chunk
                        .reset_for_schema(&self.scratch.pred_fid_schema, entries.len());
                    LayoutDecoder::decode_stage_with_scratch(
                        spec,
                        entries,
                        &self.scratch.pred_fids,
                        DecodeTarget::All,
                        &mut self.scratch.batch_pred_chunk.columns,
                        &mut self.scratch.pools.chunk(pipe_idx, Slot::Source).arena,
                        Some(fb),
                        &mut self.scratch.decode_scratch,
                    )?;
                    for (idx, &ci) in self.scratch.staged_pred_cols.iter().enumerate() {
                        core::mem::swap(
                            &mut self.scratch.pools.chunk(pipe_idx, Slot::Source).columns
                                [ci as usize],
                            &mut self.scratch.batch_pred_chunk.columns[idx],
                        );
                    }
                    if *include_meta && pred_has_meta {
                        fill_meta_cols(
                            self.scratch.pools.chunk(pipe_idx, Slot::Source),
                            projection.len(),
                            entries,
                        )?;
                    }

                    let StageOp::Filter {
                        op_index,
                        predicates,
                    } = &prog.pipelines[pipe_idx].stages[0]
                    else {
                        return Err(SagaxError::Execution(
                            "staged decode requires a leading Filter stage".to_owned(),
                        ));
                    };
                    eval_filter_stage_with_scratch(
                        *op_index,
                        predicates,
                        self.scratch.pools.chunk(pipe_idx, Slot::Source),
                        self.scratch.param_cache.args(self.params),
                        &*self.dialect,
                        &self.scratch.simd,
                        &mut self.scratch.state,
                        &mut self.scratch.filter_scratch,
                        &mut self.scratch.param_tables,
                    )?;

                    self.scratch.staged_out_cols.clear();
                    self.scratch.out_fids.clear();
                    self.scratch.out_fid_schema.clear();
                    for &c in out_cols {
                        if let Some(&fid) = projection.get(c as usize) {
                            self.scratch.staged_out_cols.push(c);
                            self.scratch.out_fids.push(fid);
                            self.scratch.out_fid_schema.push(schema[c as usize].clone());
                        }
                    }
                    if !self.scratch.out_fids.is_empty()
                        && !self
                            .scratch
                            .pools
                            .chunk(pipe_idx, Slot::Source)
                            .selection
                            .is_empty()
                    {
                        self.scratch
                            .batch_out_chunk
                            .reset_for_schema(&self.scratch.out_fid_schema, entries.len());
                        let chunk = self.scratch.pools.chunk(pipe_idx, Slot::Source);
                        LayoutDecoder::decode_stage_with_scratch(
                            spec,
                            entries,
                            &self.scratch.out_fids,
                            DecodeTarget::AtSelectedRows {
                                selection: &chunk.selection,
                                row_count: entries.len(),
                            },
                            &mut self.scratch.batch_out_chunk.columns,
                            &mut chunk.arena,
                            Some(fb),
                            &mut self.scratch.decode_scratch,
                        )?;
                        for (idx, &ci) in self.scratch.staged_out_cols.iter().enumerate() {
                            core::mem::swap(
                                &mut chunk.columns[ci as usize],
                                &mut self.scratch.batch_out_chunk.columns[idx],
                            );
                        }
                    }
                    if *include_meta && !pred_has_meta {
                        fill_meta_cols(
                            self.scratch.pools.chunk(pipe_idx, Slot::Source),
                            projection.len(),
                            entries,
                        )?;
                    }
                    self.scratch
                        .state
                        .record_fallback(self.scratch.decode_scratch.fallback_rows() - fb_before);
                    return Ok(1);
                }

                // Native tagged-i64 LayoutDecode fast path when available. FixedTuple rows carry a presence
                // bitmap the native kernels do not read, so they stay on the interpreter decoder.
                let can_native = self.scratch.state.native.layout_decode.is_some()
                    && matches!(spec.encoding, LayoutEncoding::TaggedPartList(_))
                    && !projection.is_empty()
                    && schema[..projection.len()]
                        .iter()
                        .all(|t| *t == DataType::Int64);
                let _ = spec;
                if let Some(ld_fn) = self.scratch.state.native.layout_decode
                    && can_native
                    && self.try_native_layout_decode(ld_fn, entries, projection.len())
                {
                    if *include_meta {
                        fill_meta_cols(
                            self.scratch.pools.chunk(pipe_idx, Slot::Source),
                            projection.len(),
                            entries,
                        )?;
                    }
                    return Ok(0);
                }

                let spec = self.layouts.get(layout_id).ok_or_else(|| {
                    SagaxError::Layout(format!("no layout registered for {:?}", layout_id))
                })?;
                let fb: &dyn FallbackDecoder =
                    self.fallback.as_deref().unwrap_or(&NoFallbackDecoder);
                let fb_before = self.scratch.decode_scratch.fallback_rows();
                self.scratch
                    .batch_pred_chunk
                    .reset_for_schema(&schema[..projection.len()], entries.len());
                LayoutDecoder::decode_stage_with_scratch(
                    spec,
                    entries,
                    projection,
                    DecodeTarget::All,
                    &mut self.scratch.batch_pred_chunk.columns,
                    &mut self.scratch.pools.chunk(pipe_idx, Slot::Source).arena,
                    Some(fb),
                    &mut self.scratch.decode_scratch,
                )?;
                for i in 0..self.scratch.batch_pred_chunk.columns.len() {
                    core::mem::swap(
                        &mut self.scratch.pools.chunk(pipe_idx, Slot::Source).columns[i],
                        &mut self.scratch.batch_pred_chunk.columns[i],
                    );
                }
                if *include_meta {
                    fill_meta_cols(
                        self.scratch.pools.chunk(pipe_idx, Slot::Source),
                        projection.len(),
                        entries,
                    )?;
                }
                self.scratch
                    .state
                    .record_fallback(self.scratch.decode_scratch.fallback_rows() - fb_before);
                Ok(0)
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
                self.scratch
                    .pools
                    .chunk(pipe_idx, Slot::Source)
                    .reset_for_schema(schema, entries.len());
                self.scratch.pools.chunk(pipe_idx, Slot::Source).row_count = entries.len();
                self.scratch
                    .pools
                    .chunk(pipe_idx, Slot::Source)
                    .selection
                    .reset_flat(entries.len());
                let fb: &dyn FallbackDecoder =
                    self.fallback.as_deref().unwrap_or(&NoFallbackDecoder);
                let fb_before = self.scratch.decode_scratch.fallback_rows();
                let chunk = self.scratch.pools.chunk(pipe_idx, Slot::Source);
                LayoutDecoder::decode_stage_with_scratch(
                    spec,
                    entries,
                    key_fields,
                    DecodeTarget::All,
                    &mut chunk.columns,
                    &mut chunk.arena,
                    Some(fb),
                    &mut self.scratch.decode_scratch,
                )?;
                self.scratch
                    .state
                    .record_fallback(self.scratch.decode_scratch.fallback_rows() - fb_before);
                Ok(0)
            }
            _ => Err(SagaxError::Protocol(
                "RowPage provided for non-row-layout source".to_owned(),
            )),
        }
    }

    fn try_native_layout_decode(
        &mut self,
        ld_fn: unsafe extern "C" fn(
            *const core::ffi::c_void,
            *const u8,
            usize,
            *mut i64,
            *mut u8,
        ) -> i32,
        entries: &[RowEntry<'_>],
        n_fields: usize,
    ) -> bool {
        let pipe_idx = self.scratch.state.pipeline_idx;
        self.scratch.native_decode_i64.resize(n_fields, 0);
        self.scratch.native_decode_valid.resize(n_fields, 0);
        let helpers_ptr = self.scratch.state.native.helpers_ptr;
        let s = &mut *self.scratch;
        let cols = &mut s.pools.chunk(pipe_idx, Slot::Source).columns[..n_fields];
        let vals = &mut s.native_decode_i64[..n_fields];
        let valid = &mut s.native_decode_valid[..n_fields];
        for entry in entries {
            valid.fill(0);
            let rc = unsafe {
                ld_fn(
                    helpers_ptr,
                    entry.value.as_ptr(),
                    entry.value.len(),
                    vals.as_mut_ptr(),
                    valid.as_mut_ptr(),
                )
            };
            if rc != 0 {
                // Reset partially populated columns before falling back to generic LayoutDecoder.
                for col in cols.iter_mut() {
                    col.clear();
                }
                return false;
            }
            for ((col, &ok), &val) in cols.iter_mut().zip(valid.iter()).zip(vals.iter()) {
                if ok != 0 {
                    if let ColumnData::Int64(v) = &mut col.data {
                        // SAFETY: the caller meets the `Buf::lend` contract: no per-value write until the buffer is cleared or owned.
                        unsafe { v.vec_mut() }.push(val);
                    }
                    col.validity.push(true);
                } else {
                    col.push_null();
                }
            }
        }
        true
    }
}
