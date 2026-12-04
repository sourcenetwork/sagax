//! Source page/batch decoding, `FallbackDecoder` counting, and `IndexScan` key fetching.

use core::sync::atomic::{AtomicU64, Ordering};

use sagax_core::{DataType, FieldId, Result, SagaxError, ScalarValue};
use sagax_data::layout::{LayoutEncoding, NoFallbackDecoder};
use sagax_data::vector::ColumnData;
use sagax_data::{DecodeTarget, FallbackDecoder, LayoutDecoder, LayoutId, RowEntry};

use super::place::place_dense_col;
use super::pools::Slot;
use super::sinks::{chunk_to_rows, fill_chunk_from_rows, fill_meta_cols};
use super::{DriverCore, KeysRequest, PipeStageWait, ResumeInput, RowSink, Step};
use crate::bytecode::{BytecodeProgram, PipelineSource, StageOp};
use crate::interpreter::eval_filter_stage_with_scratch;

struct CountingFallback<'a> {
    inner: Option<&'a dyn FallbackDecoder>,
    count: AtomicU64,
}

impl<'a> FallbackDecoder for CountingFallback<'a> {
    fn decode_fallback(
        &self,
        layout_id: LayoutId,
        entry: &RowEntry<'_>,
        wanted: &[FieldId],
    ) -> Result<Vec<ScalarValue>> {
        let res = match self.inner {
            Some(fb) => fb.decode_fallback(layout_id, entry, wanted)?,
            None => NoFallbackDecoder.decode_fallback(layout_id, entry, wanted)?,
        };
        self.count.fetch_add(1, Ordering::Relaxed);
        Ok(res)
    }
}

impl DriverCore<'_> {
    pub(super) fn process_source_input(
        &mut self,
        prog: &BytecodeProgram,
        input: ResumeInput<'_>,
        _cursor: u64,
        budget_left: &mut usize,
        sink: &mut dyn RowSink,
    ) -> Result<Option<Step>> {
        let pipe_idx = self.scratch.state.pipeline_idx;
        let source = &prog.pipelines[pipe_idx].source;
        let cap = self.scratch.state.knobs.chunk_cap.max(1);
        let stop_after = self.scan_stop_bound(prog);

        match input {
            ResumeInput::Page(page) => {
                if page.entries.is_empty() {
                    self.source_eof = true;
                    return Ok(None);
                }
                let max_take = stop_after
                    .map_or(page.entries.len(), |s| {
                        s.saturating_sub(self.scan_rows_seen)
                    })
                    .min(page.entries.len());
                self.scan_rows_seen += max_take;
                if let Some(s) = stop_after
                    && self.scan_rows_seen >= s
                {
                    self.source_eof = true;
                }
                if let PipelineSource::IndexScan {
                    fetch_docs: true,
                    collection,
                    key_fields,
                    schema,
                    ..
                } = source
                {
                    let rows = self.decode_page_as_rows(prog, source, &page.entries[..max_take])?;
                    self.scratch.state.stats.total_rows_in += rows.len() as u64;
                    let keys: Vec<ScalarValue> = rows
                        .iter()
                        .map(|r| r.first().cloned().unwrap_or(ScalarValue::Null))
                        .collect();
                    self.wait = PipeStageWait::WaitingIndexDocs {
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

                let slice_entries = &page.entries[..max_take];
                self.scratch.state.stats.total_rows_in += slice_entries.len() as u64;
                let mut start = 0usize;
                while start < slice_entries.len() {
                    let end = (start + cap).min(slice_entries.len());
                    let slice = &slice_entries[start..end];
                    start = end;

                    let next_stage_idx = self.decode_row_chunk_into_scratch(prog, source, slice)?;
                    if let Some(step) = self.run_chunk_through_stages(
                        prog,
                        Slot::Source,
                        next_stage_idx,
                        budget_left,
                        sink,
                    )? {
                        while start < slice_entries.len() {
                            let rem_end = (start + cap).min(slice_entries.len());
                            let rem_slice = &slice_entries[start..rem_end];
                            start = rem_end;
                            let rem_next =
                                self.decode_row_chunk_into_scratch(prog, source, rem_slice)?;
                            let rem_rows =
                                chunk_to_rows(self.scratch.pools.chunk(pipe_idx, Slot::Source));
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
                let max_take = stop_after
                    .map_or(batch.len, |s| s.saturating_sub(self.scan_rows_seen))
                    .min(batch.len);
                self.scan_rows_seen += max_take;
                if let Some(s) = stop_after
                    && self.scan_rows_seen >= s
                {
                    self.source_eof = true;
                }
                self.scratch.state.stats.total_rows_in += max_take as u64;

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
                    return self.process_staged_batch(
                        prog,
                        batch,
                        max_take,
                        cap,
                        budget_left,
                        sink,
                    );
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
                let mut start = 0usize;
                while start < max_take {
                    let end = (start + cap).min(max_take);
                    let source_chunk = self.scratch.pools.chunk(pipe_idx, Slot::Source);
                    source_chunk.reset_for_schema(schema, end - start);
                    unsafe { batch.load_chunk_range(projection, start, end, false, source_chunk)? };
                    start = end;
                    let res =
                        self.run_chunk_through_stages(prog, Slot::Source, 0, budget_left, sink);
                    if let Some(step) = res? {
                        while start < max_take {
                            let rem_end = (start + cap).min(max_take);
                            let source_chunk = self.scratch.pools.chunk(pipe_idx, Slot::Source);
                            source_chunk.reset_for_schema(schema, rem_end - start);
                            unsafe {
                                batch.load_chunk_range(
                                    projection,
                                    start,
                                    rem_end,
                                    false,
                                    source_chunk,
                                )?
                            };
                            start = rem_end;
                            let rem_rows = chunk_to_rows(source_chunk);
                            self.pending_chunks.push_back((rem_rows, 0));
                        }
                        return Ok(Some(step));
                    }
                }
                Ok(None)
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
                    self.wait = PipeStageWait::WaitingIndexDocs {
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
                while start < rows.len() {
                    let end = (start + cap).min(rows.len());
                    fill_chunk_from_rows(
                        self.scratch.pools.chunk(pipe_idx, Slot::Source),
                        &rows[start..end],
                        &schema,
                    )?;
                    start = end;
                    if let Some(step) =
                        self.run_chunk_through_stages(prog, Slot::Source, 0, budget_left, sink)?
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
                self.scratch.state.stats.total_rows_in += rows.len() as u64;
                let schema = source.schema().to_vec();
                fill_chunk_from_rows(
                    self.scratch.pools.chunk(pipe_idx, Slot::Source),
                    &rows,
                    &schema,
                )?;
                self.run_chunk_through_stages(prog, Slot::Source, 0, budget_left, sink)
            }
            ResumeInput::HostColumns(_) => Err(SagaxError::Protocol(
                "unexpected HostColumns for source input".to_owned(),
            )),
        }
    }

    fn process_staged_batch(
        &mut self,
        prog: &BytecodeProgram,
        batch: sagax_data::ColumnBatch<'_>,
        max_take: usize,
        cap: usize,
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

        let mut start = 0usize;
        let mut step = None;
        while start < max_take {
            let end = (start + cap).min(max_take);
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
                &self.simd,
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
            start = end;
            if step.is_some() {
                // vertexia: lent columns are boxed into rows to outlive the borrow; a zero-copy
                // resume needs a retained batch handle.
                let rows: Vec<Vec<ScalarValue>> = (0..chunk.selection.len())
                    .map(|pos| {
                        let phys = chunk.selection.get(pos) as usize;
                        chunk
                            .columns
                            .iter()
                            .enumerate()
                            .map(|(ci, c)| {
                                let ci = ci as u16;
                                if out_cols.contains(&ci) || pred_cols.contains(&ci) {
                                    unsafe { c.get_scalar(phys) }
                                } else {
                                    ScalarValue::Null
                                }
                            })
                            .collect()
                    })
                    .collect();
                if !rows.is_empty() {
                    self.pending_chunks.push_back((rows, 1));
                }
                continue;
            }
            step = self.run_chunk_through_stages(prog, Slot::Source, 1, budget_left, sink)?;
        }
        Ok(step)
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
                    let fb = CountingFallback {
                        inner: self.fallback.as_deref(),
                        count: AtomicU64::new(0),
                    };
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
                        Some(&fb),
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
                        &self.simd,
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
                            Some(&fb),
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
                        .record_fallback(fb.count.load(Ordering::Relaxed));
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
                let fb = CountingFallback {
                    inner: self.fallback.as_deref(),
                    count: AtomicU64::new(0),
                };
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
                    Some(&fb),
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
                    .record_fallback(fb.count.load(Ordering::Relaxed));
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
                let fb = CountingFallback {
                    inner: self.fallback.as_deref(),
                    count: AtomicU64::new(0),
                };
                let chunk = self.scratch.pools.chunk(pipe_idx, Slot::Source);
                LayoutDecoder::decode_stage_with_scratch(
                    spec,
                    entries,
                    key_fields,
                    DecodeTarget::All,
                    &mut chunk.columns,
                    &mut chunk.arena,
                    Some(&fb),
                    &mut self.scratch.decode_scratch,
                )?;
                self.scratch
                    .state
                    .record_fallback(fb.count.load(Ordering::Relaxed));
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
        for entry in entries {
            self.scratch.native_decode_valid.fill(0);
            let rc = unsafe {
                ld_fn(
                    helpers_ptr,
                    entry.value.as_ptr(),
                    entry.value.len(),
                    self.scratch.native_decode_i64.as_mut_ptr(),
                    self.scratch.native_decode_valid.as_mut_ptr(),
                )
            };
            if rc != 0 {
                // Reset partially populated columns before falling back to generic LayoutDecoder.
                for col in &mut self.scratch.pools.chunk(pipe_idx, Slot::Source).columns[..n_fields]
                {
                    col.clear();
                }
                return false;
            }
            for f_idx in 0..n_fields {
                let col = &mut self.scratch.pools.chunk(pipe_idx, Slot::Source).columns[f_idx];
                if self.scratch.native_decode_valid[f_idx] != 0 {
                    if let ColumnData::Int64(v) = &mut col.data {
                        v.push(self.scratch.native_decode_i64[f_idx]);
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
