//! Source page/batch decoding, fallback counting, and `IndexScan` key fetching.

use sagax_core::{DataType, Result, SagaxError, ScalarValue};
use sagax_data::layout::{LayoutEncoding, NoFallbackDecoder};
use sagax_data::vector::ColumnData;
use sagax_data::{DataChunk, FallbackDecoder, LayoutId, RowEntry, RowPage};

use super::cursor::{HeldChunk, HeldSource, InputCursor, InputId};
use super::pools::Slot;
use super::row_program::{PipeProgram, input_form};
use super::sinks::{chunk_to_rows, fill_chunk_from_rows, fill_meta_cols};
use super::stages::emit_shape;
use super::{DriverCore, KeysRequest, PipeStageWait, ResumeInput, RowSink, Step};
use crate::bytecode::{BytecodeProgram, PipelineSource, StageOp};
use crate::interpreter::eval_filter_stage_with_scratch;
use crate::state::TaggedDecodeFn;
use sagax_data::native::KernelClass;

/// Extract `len` LSB-first bits starting at `bit_start` from `src` into `dst`.
/// Returns `true` if at least one extracted bit is set.
fn extract_bit_range(src: &[u64], bit_start: usize, len: usize, dst: &mut Vec<u64>) -> bool {
    let wc = len.div_ceil(64);
    dst.clear();
    dst.resize(wc, 0);
    if len == 0 {
        return false;
    }
    let word_off = bit_start / 64;
    let bit_off = bit_start % 64;
    let mut any = 0u64;
    for (i, out_w) in dst.iter_mut().enumerate() {
        let lo = src.get(word_off + i).copied().unwrap_or(0);
        let mut w = if bit_off == 0 {
            lo
        } else {
            let hi = src.get(word_off + i + 1).copied().unwrap_or(0);
            (lo >> bit_off) | (hi << (64 - bit_off))
        };
        if i + 1 == wc {
            let rem = len % 64;
            if rem > 0 {
                w &= (1u64 << rem) - 1;
            }
        }
        *out_w = w;
        any |= w;
    }
    any != 0
}

/// Size a pooled source chunk for `rows` rows of `schema`, every row selected.
fn reset_source_chunk(chunk: &mut DataChunk, schema: &[DataType], rows: usize) {
    chunk.reset_for_schema(schema, rows);
    chunk.row_count = rows;
    chunk.selection.reset_flat(rows);
}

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
        let stop_after = self.scan_stop_bound(prog);

        match input {
            ResumeInput::Page(page) => {
                self.process_page(prog, (page, None), fresh, stop_after, budget_left, sink)
            }
            ResumeInput::MaskedPage { page, mask } => self.process_page(
                prog,
                (page, Some(mask)),
                fresh,
                stop_after,
                budget_left,
                sink,
            ),
            ResumeInput::Batch(batch) => {
                self.process_batch(prog, (batch, false), fresh, stop_after, budget_left, sink)
            }
            ResumeInput::CheckedBatch(checked) => self.process_batch(
                prog,
                (*checked.batch(), true),
                fresh,
                stop_after,
                budget_left,
                sink,
            ),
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
                let mut rows = rows;
                rows.truncate(max_take);
                self.scratch.state.stats.total_rows_in += rows.len() as u64;
                if let PipelineSource::IndexScan {
                    fetch_docs: true,
                    collection,
                    key_fields,
                    ..
                } = source
                {
                    let keys: Vec<ScalarValue> = rows
                        .iter()
                        .map(|r| r.first().cloned().unwrap_or(ScalarValue::Null))
                        .collect();
                    self.scratch.wait = PipeStageWait::WaitingIndexDocs {
                        requested_keys: keys.clone(),
                    };
                    self.scratch.state.stats.steps_requested += 1;
                    return Ok(Some(Step::NeedKeys(KeysRequest {
                        collection: *collection,
                        keys,
                        projection: key_fields.clone(),
                    })));
                }
                if rows.is_empty() {
                    return Ok(None);
                }
                self.admit_owned_rows(prog, rows, budget_left, sink)
            }
            ResumeInput::Keys(pairs) => {
                self.source_eof = true;
                let rows: Vec<Vec<ScalarValue>> = pairs.into_iter().map(|(_, r)| r).collect();
                self.scratch.state.stats.total_rows_in += rows.len() as u64;
                self.admit_owned_rows(prog, rows, budget_left, sink)
            }
            ResumeInput::HostColumns(_) => Err(SagaxError::Protocol(
                "unexpected HostColumns for source input".to_owned(),
            )),
            ResumeInput::AccessMask(_) => Err(SagaxError::Protocol(
                "unexpected AccessMask for source input".to_owned(),
            )),
        }
    }

    /// Admit owned rows a chunk at a time while budget is left, charging each chunk once. When the
    /// budget or the sink stops the run, the rows not yet admitted move to the pending chunks.
    pub(super) fn admit_owned_rows(
        &mut self,
        prog: &BytecodeProgram,
        rows: Vec<Vec<ScalarValue>>,
        budget_left: &mut usize,
        sink: &mut dyn RowSink,
    ) -> Result<Option<Step>> {
        let pipe_idx = self.scratch.state.pipeline_idx;
        let cap = self.scratch.state.knobs.chunk_cap.max(1);
        let schema = prog.pipelines[pipe_idx].source.schema().to_vec();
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
                self.run_chunk_through_stages(prog, Slot::Source, 0, false, false, sink)?
            {
                stopped = Some(step);
                break;
            }
        }
        if start < rows.len() {
            let mut rest = rows.into_iter();
            rest.by_ref().take(start).for_each(drop);
            self.pending_chunks.push_back((rest, 0));
        }
        Ok(stopped)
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
        self.scratch.cursor = Some(InputCursor {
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
        let Some(held) = self.scratch.cursor.as_mut().and_then(|c| c.held.take()) else {
            return Ok(None);
        };
        let pipe_idx = self.scratch.state.pipeline_idx;
        let pipe = &prog.pipelines[pipe_idx];
        if held.next_stage < pipe.stages.len() && held.start < held.end {
            // A join stopped inside the chunk: the probes continue, deepest stage first.
            let step = self.resume_join_hold(prog, true, sink)?;
            if step.is_some()
                && let Some(p) = self.scratch.pending_hold.take()
                && let Some(c) = self.scratch.cursor.as_mut()
            {
                c.held = Some(HeldChunk {
                    emit_pos: p.emit_pos,
                    slot: p.slot,
                    next_stage: p.stage.unwrap_or(pipe.stages.len()),
                    ..held
                });
            }
            return Ok(step);
        }
        let shape = emit_shape(pipe)
            .filter(|_| held.next_stage == pipe.stages.len() && held.start < held.end);
        let Some(shape) = shape else {
            return Err(SagaxError::Execution(
                "a held chunk does not belong to the current pipeline".to_owned(),
            ));
        };
        let step = self.emit_rows_from(held.slot, held.emit_pos, shape, true, sink)?;
        if step.is_some()
            && let Some(p) = self.scratch.pending_hold.take()
            && let Some(c) = self.scratch.cursor.as_mut()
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
        (page, pre_mask): (RowPage<'_>, Option<&[u64]>),
        fresh: bool,
        stop_after: Option<usize>,
        budget_left: &mut usize,
        sink: &mut dyn RowSink,
    ) -> Result<Option<Step>> {
        let pipe_idx = self.scratch.state.pipeline_idx;
        let source = &prog.pipelines[pipe_idx].source;
        let stages = prog.pipelines[pipe_idx].stages.len();
        let cap = self.scratch.state.knobs.chunk_cap.max(1);
        if let Some(mask) = pre_mask {
            let need_words = page.entries.len().div_ceil(64);
            if mask.len() < need_words {
                return Err(SagaxError::Protocol(format!(
                    "MaskedPage bitmask too short: got {} words for {} entries",
                    mask.len(),
                    page.entries.len()
                )));
            }
        }
        let effective_stop_after = if pre_mask.is_some() { None } else { stop_after };
        if fresh {
            self.open_cursor(
                InputId::page(&page, pre_mask),
                page.entries.len(),
                effective_stop_after,
            );
        }
        self.scratch.pending_hold = None;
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
            ..
        } = source
        {
            // The documents are fetched for the whole page at once: it is one chunk.
            let Some((start, end)) =
                self.admit_chunk(usize::MAX, effective_stop_after, budget_left)
            else {
                return Ok(self.yield_if_open());
            };
            let entries = page.entries.get(start..end).ok_or_else(mismatch)?;
            let pre_masked = if let Some(mask) = pre_mask {
                let any_allowed =
                    extract_bit_range(mask, start, end - start, &mut self.scratch.pre_mask_words);
                if !any_allowed {
                    return Ok(self.yield_if_open());
                }
                true
            } else {
                false
            };
            let _ = self.decode_row_chunk_into_scratch(prog, source, entries, pre_masked)?;
            let chunk = self.scratch.pools.chunk(pipe_idx, Slot::Source);
            if pre_masked {
                chunk
                    .selection
                    .and_bitmap(&self.scratch.pre_mask_words, entries.len());
            }
            if chunk.selection.is_empty() {
                chunk.reset();
                return Ok(self.yield_if_open());
            }
            let rows = chunk_to_rows(chunk);
            let keys: Vec<ScalarValue> = rows
                .iter()
                .map(|r| r.first().cloned().unwrap_or(ScalarValue::Null))
                .collect();
            self.scratch.wait = PipeStageWait::WaitingIndexDocs {
                requested_keys: keys.clone(),
            };
            self.scratch.state.stats.steps_requested += 1;
            return Ok(Some(Step::NeedKeys(KeysRequest {
                collection: *collection,
                keys,
                projection: key_fields.clone(),
            })));
        }

        while let Some((start, end)) = self.admit_chunk(cap, effective_stop_after, budget_left) {
            let slice = page.entries.get(start..end).ok_or_else(mismatch)?;
            let pre_masked = if let Some(mask) = pre_mask {
                let any_allowed =
                    extract_bit_range(mask, start, end - start, &mut self.scratch.pre_mask_words);
                if !any_allowed {
                    continue;
                }
                true
            } else {
                false
            };
            let next_stage_idx =
                self.decode_row_chunk_into_scratch(prog, source, slice, pre_masked)?;
            if pre_masked {
                // Defense-in-depth: intersect the pre-mask again after decoding so no
                // decode branch or shortcut can ever resurrect a denied row.
                let chunk = self.scratch.pools.chunk(pipe_idx, Slot::Source);
                chunk
                    .selection
                    .and_bitmap(&self.scratch.pre_mask_words, slice.len());
            }
            if self
                .scratch
                .pools
                .chunk(pipe_idx, Slot::Source)
                .selection
                .is_empty()
            {
                self.scratch.pools.chunk(pipe_idx, Slot::Source).reset();
                continue;
            }
            if let Some(step) = self.run_chunk_through_stages(
                prog,
                Slot::Source,
                next_stage_idx,
                true,
                pre_masked,
                sink,
            )? {
                if !matches!(step, Step::NeedAccessMask(_)) {
                    self.hold_stopped_chunk(start, end, stages, HeldSource::Page(slice));
                }
                return Ok(Some(step));
            }
        }
        Ok(self.yield_if_open())
    }

    fn process_batch(
        &mut self,
        prog: &BytecodeProgram,
        (batch, checked): (sagax_data::ColumnBatch<'_>, bool),
        fresh: bool,
        stop_after: Option<usize>,
        budget_left: &mut usize,
        sink: &mut dyn RowSink,
    ) -> Result<Option<Step>> {
        let pipe_idx = self.scratch.state.pipeline_idx;
        let source = &prog.pipelines[pipe_idx].source;
        let stages = prog.pipelines[pipe_idx].stages.len();
        let cap = self.scratch.state.knobs.chunk_cap.max(1);
        let staged = Self::staged_batch(prog, pipe_idx);
        if staged {
            self.split_staged_columns(prog, pipe_idx);
        }
        if fresh {
            // Once per batch, before the cursor opens: a batch that fails it opens no cursor, so
            // passing it again fails again. Later calls are tied to these buffers by the cursor's
            // buffer identity, and the bind clamps whatever it reads.
            if !checked {
                self.scratch.state.stats.batches_checked += 1;
                if staged {
                    batch.check_columns(&self.scratch.pred_fids)?;
                    batch.check_columns(&self.scratch.out_fids)?;
                } else if let Some(projection) = Self::batch_projection(source) {
                    batch.check_columns(projection)?;
                }
            }
            self.open_cursor(InputId::batch(&batch), batch.len, stop_after);
            let words = &mut self.scratch.batch_ident;
            words.clear();
            HeldSource::Batch(&batch).words(&mut |w| words.push(w));
        }
        self.scratch.pending_hold = None;
        self.rebind_held(prog, &batch, staged)?;
        if let Some(step) = self.emit_held(prog, sink)? {
            return Ok(Some(step));
        }
        if staged {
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
            // SAFETY: `check_columns` passed for this batch when it was opened, and the
            // cursor's input check (L1) keeps every later call on the same buffers.
            unsafe { batch.bind_range(projection, start, end, source_chunk)? };
            if let Some(step) =
                self.run_chunk_through_stages(prog, Slot::Source, 0, true, false, sink)?
            {
                if !matches!(step, Step::NeedAccessMask(_)) {
                    self.hold_stopped_chunk(start, end, stages, HeldSource::Batch(&batch));
                }
                return Ok(Some(step));
            }
        }
        let open = self.yield_if_open();
        if open.is_none() {
            self.scratch.release_lent();
        }
        Ok(open)
    }

    /// Whether a batch for the pipeline `pipe_idx` takes the staged path: predicate columns are
    /// bound first and the output columns after the leading filter ran.
    fn staged_batch(prog: &BytecodeProgram, pipe_idx: usize) -> bool {
        matches!(
            &prog.pipelines[pipe_idx].source,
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
        )
    }

    /// The fields a batch is bound from for a source that reads batches.
    fn batch_projection(source: &PipelineSource) -> Option<&[sagax_core::FieldId]> {
        match source {
            PipelineSource::Scan { projection, .. } => Some(projection),
            PipelineSource::IndexScan { key_fields, .. } => Some(key_fields),
            PipelineSource::KeyLookup { projection, .. } => Some(projection),
            _ => None,
        }
    }

    /// Fill the staged field lists: the predicate fields (bound for every row) and the output
    /// fields no predicate binds already (bound for the selected rows only), with their types.
    fn split_staged_columns(&mut self, prog: &BytecodeProgram, pipe_idx: usize) {
        let PipelineSource::Scan {
            projection,
            schema,
            pred_cols,
            out_cols,
            ..
        } = &prog.pipelines[pipe_idx].source
        else {
            return;
        };
        let s = &mut self.scratch;
        s.pred_fids.clear();
        s.pred_fid_schema.clear();
        for &c in pred_cols {
            s.pred_fids.push(projection[c as usize]);
            s.pred_fid_schema.push(schema[c as usize].clone());
        }
        s.out_fids.clear();
        s.out_fid_schema.clear();
        for &c in out_cols.iter().filter(|c| !pred_cols.contains(c)) {
            s.out_fids.push(projection[c as usize]);
            s.out_fid_schema.push(schema[c as usize].clone());
        }
    }

    /// Bind the predicate fields of rows `start..end` into the source chunk, whose columns are
    /// cleared and typed by the caller.
    fn bind_staged_pred(
        &mut self,
        prog: &BytecodeProgram,
        batch: &sagax_data::ColumnBatch<'_>,
        start: usize,
        end: usize,
    ) -> Result<()> {
        let pipe_idx = self.scratch.state.pipeline_idx;
        let PipelineSource::Scan { pred_cols, .. } = &prog.pipelines[pipe_idx].source else {
            return Ok(());
        };
        let s = &mut self.scratch;
        s.batch_pred_chunk
            .reset_for_schema(&s.pred_fid_schema, end - start);
        // SAFETY: the batch was checked when opened and the input is verified on every call.
        unsafe { batch.bind_range(&s.pred_fids, start, end, &mut s.batch_pred_chunk)? };
        let chunk = s.pools.chunk(pipe_idx, Slot::Source);
        for (idx, &ci) in pred_cols.iter().enumerate() {
            core::mem::swap(
                &mut chunk.columns[ci as usize],
                &mut s.batch_pred_chunk.columns[idx],
            );
        }
        Ok(())
    }

    /// Bind the output-only fields of rows `start..end` into the source chunk for the rows its
    /// selection keeps: fixed-width values and validity are lent whole, strings get views for
    /// the selected rows only.
    fn bind_staged_out(
        &mut self,
        prog: &BytecodeProgram,
        batch: &sagax_data::ColumnBatch<'_>,
        start: usize,
        end: usize,
    ) -> Result<()> {
        let pipe_idx = self.scratch.state.pipeline_idx;
        let PipelineSource::Scan {
            pred_cols,
            out_cols,
            ..
        } = &prog.pipelines[pipe_idx].source
        else {
            return Ok(());
        };
        let s = &mut self.scratch;
        if s.out_fids.is_empty() {
            return Ok(());
        }
        let chunk = s.pools.chunk(pipe_idx, Slot::Source);
        chunk
            .selection
            .materialize_into(&mut s.filter_scratch.indices);
        s.batch_out_chunk
            .reset_for_schema(&s.out_fid_schema, end - start);
        s.batch_out_chunk.row_count = end - start;
        s.batch_out_chunk
            .selection
            .set_indices(&s.filter_scratch.indices);
        // SAFETY: as in `bind_staged_pred`.
        unsafe { batch.bind_range(&s.out_fids, start, end, &mut s.batch_out_chunk)? };
        let outs = out_cols.iter().filter(|c| !pred_cols.contains(c));
        for (idx, &ci) in outs.enumerate() {
            core::mem::swap(
                &mut chunk.columns[ci as usize],
                &mut s.batch_out_chunk.columns[idx],
            );
        }
        Ok(())
    }

    /// Bind the columns of a held source chunk again from the batch the host passed again (the
    /// cursor verified it is the one the chunk was bound from), so the lent pointers a held chunk
    /// reads come from this call's borrow. A held chunk in a stage slot has its own copies and
    /// views, checked as the held identity.
    fn rebind_held(
        &mut self,
        prog: &BytecodeProgram,
        batch: &sagax_data::ColumnBatch<'_>,
        staged: bool,
    ) -> Result<()> {
        let Some(h) = self
            .scratch
            .cursor
            .as_ref()
            .and_then(|c| c.held)
            .filter(|h| h.slot == Slot::Source)
        else {
            return Ok(());
        };
        let pipe_idx = self.scratch.state.pipeline_idx;
        if staged {
            self.bind_staged_pred(prog, batch, h.start, h.end)?;
            return self.bind_staged_out(prog, batch, h.start, h.end);
        }
        let Some(projection) = Self::batch_projection(&prog.pipelines[pipe_idx].source) else {
            return Ok(());
        };
        let chunk = self.scratch.pools.chunk(pipe_idx, Slot::Source);
        // SAFETY: as in `bind_staged_pred`. The chunk keeps its selection, so only the selected
        // rows of string columns are bound again.
        unsafe { batch.bind_range(projection, h.start, h.end, chunk) }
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
        let PipelineSource::Scan { schema, .. } = &prog.pipelines[pipe_idx].source else {
            return Err(SagaxError::Execution(
                "staged batch requires a Scan source".to_owned(),
            ));
        };
        let stages = prog.pipelines[pipe_idx].stages.len();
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
            self.bind_staged_pred(prog, &batch, start, end)?;
            self.scratch
                .state
                .native
                .note_filter_interpreted(op_index, end - start);
            let chunk = self.scratch.pools.chunk(pipe_idx, Slot::Source);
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
                self.bind_staged_out(prog, &batch, start, end)?;
            }
            if let Some(step) =
                self.run_chunk_through_stages(prog, Slot::Source, 1, true, false, sink)?
            {
                if !matches!(step, Step::NeedAccessMask(_)) {
                    self.hold_stopped_chunk(start, end, stages, HeldSource::Batch(&batch));
                }
                return Ok(Some(step));
            }
        }
        let open = self.yield_if_open();
        if open.is_none() {
            self.scratch.release_lent();
        }
        Ok(open)
    }

    /// Decode a chunk of a row page straight into the pooled source chunk through the pipeline's
    /// decode program, and return the stage index the chunk continues from: `1` when the leading
    /// filter already ran, `0` otherwise. When `pre_masked` is `true`, `self.scratch.pre_mask_words`
    /// is applied to the chunk selection before decoding so denied rows are never decoded or filtered.
    pub(super) fn decode_row_chunk_into_scratch(
        &mut self,
        prog: &BytecodeProgram,
        source: &PipelineSource,
        entries: &[RowEntry<'_>],
        pre_masked: bool,
    ) -> Result<usize> {
        let pipe_idx = self.scratch.state.pipeline_idx;
        let has_leading_filter = matches!(
            prog.pipelines[pipe_idx].stages.first(),
            Some(StageOp::Filter { .. })
        );
        // A decode has no operator of its own: its entry carries the key of its pipeline, which
        // matches no stage, so a decode never runs on another pipeline (`u16::MAX` when the key
        // does not fit: no entry).
        let decode_op = prog.decode_key(pipe_idx).unwrap_or(u16::MAX);
        let form = input_form(source, &self.layouts);
        for class in [KernelClass::LayoutWalk, KernelClass::LayoutDecode] {
            self.scratch
                .state
                .native
                .note_interpreted(decode_op, class, entries.len());
        }
        let digest = self.layouts.digest();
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
                reset_source_chunk(
                    self.scratch.pools.chunk(pipe_idx, Slot::Source),
                    schema,
                    entries.len(),
                );
                if pre_masked {
                    let chunk = self.scratch.pools.chunk(pipe_idx, Slot::Source);
                    chunk
                        .selection
                        .set_from_bitmap(&self.scratch.pre_mask_words, entries.len());
                    chunk.selection.ensure_indices();
                }

                let pred_has_meta = pred_cols.iter().any(|&c| (c as usize) >= projection.len());
                let out_has_fields = out_cols.iter().any(|&c| (c as usize) < projection.len());
                let fb_before = self.scratch.decode_scratch.fallback_rows();

                if out_has_fields && has_leading_filter {
                    let fb: &dyn FallbackDecoder =
                        self.fallback.as_deref().unwrap_or(&NoFallbackDecoder);
                    let StageOp::Filter {
                        op_index,
                        predicates,
                    } = &prog.pipelines[pipe_idx].stages[0]
                    else {
                        return Err(SagaxError::Execution(
                            "staged decode requires a leading Filter stage".to_owned(),
                        ));
                    };
                    {
                        let s = &mut *self.scratch;
                        let program = Self::row_program(&mut s.row_programs, pipe_idx)?;
                        let chunk = s.pools.chunk(pipe_idx, Slot::Source);
                        program.ensure_scan(
                            spec,
                            digest,
                            projection,
                            &chunk.columns,
                            pred_cols,
                            out_cols,
                        )?;
                        let native = s
                            .state
                            .native
                            .walk(decode_op, form, program.main_slots(), entries.len())
                            .filter(|_| !program.is_split());
                        s.state.stats.native_calls += u64::from(native.is_some());
                        program.first_stage(
                            entries,
                            chunk,
                            pre_masked,
                            Some(fb),
                            &mut s.row_table,
                            &mut s.decode_scratch,
                            &mut s.col_perm,
                            native.as_ref(),
                        )?;
                    }
                    if *include_meta && pred_has_meta {
                        fill_meta_cols(
                            self.scratch.pools.chunk(pipe_idx, Slot::Source),
                            projection.len(),
                            entries,
                        )?;
                    }
                    self.scratch
                        .state
                        .native
                        .note_filter_interpreted(*op_index, entries.len());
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
                    {
                        let s = &mut *self.scratch;
                        let program = Self::row_program(&mut s.row_programs, pipe_idx)?;
                        let native = s
                            .state
                            .native
                            .walk(decode_op, form, program.main_slots(), entries.len())
                            .filter(|_| !program.is_split());
                        let chunk = s.pools.chunk(pipe_idx, Slot::Source);
                        if program.has_second_stage() && !chunk.selection.is_empty() {
                            program.second_stage(
                                entries,
                                chunk,
                                Some(fb),
                                &mut s.row_table,
                                &mut s.decode_scratch,
                                &mut s.col_perm,
                                native.as_ref(),
                            )?;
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
                let tagged =
                    self.scratch
                        .state
                        .native
                        .tagged_decode(decode_op, form, projection.len());
                let can_native = !pre_masked
                    && tagged.is_some()
                    && matches!(spec.encoding, LayoutEncoding::TaggedPartList(_))
                    && !projection.is_empty()
                    && schema[..projection.len()]
                        .iter()
                        .all(|t| *t == DataType::Int64);
                if let Some(ld_fn) = tagged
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

                // The native call took `self` mutably, so the layout and the fallback are fetched again.
                let spec = self.layouts.get(layout_id).ok_or_else(|| {
                    SagaxError::Layout(format!("no layout registered for {:?}", layout_id))
                })?;
                let fb: &dyn FallbackDecoder =
                    self.fallback.as_deref().unwrap_or(&NoFallbackDecoder);
                {
                    let s = &mut *self.scratch;
                    let program = Self::row_program(&mut s.row_programs, pipe_idx)?;
                    program.ensure_identity(spec, digest, projection)?;
                    let native =
                        s.state
                            .native
                            .walk(decode_op, form, program.main_slots(), entries.len());
                    s.state.stats.native_calls += u64::from(native.is_some());
                    program.first_stage(
                        entries,
                        s.pools.chunk(pipe_idx, Slot::Source),
                        pre_masked,
                        Some(fb),
                        &mut s.row_table,
                        &mut s.decode_scratch,
                        &mut s.col_perm,
                        native.as_ref(),
                    )?;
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
                reset_source_chunk(
                    self.scratch.pools.chunk(pipe_idx, Slot::Source),
                    schema,
                    entries.len(),
                );
                if pre_masked {
                    let chunk = self.scratch.pools.chunk(pipe_idx, Slot::Source);
                    chunk
                        .selection
                        .set_from_bitmap(&self.scratch.pre_mask_words, entries.len());
                    chunk.selection.ensure_indices();
                }
                let fb: &dyn FallbackDecoder =
                    self.fallback.as_deref().unwrap_or(&NoFallbackDecoder);
                let fb_before = self.scratch.decode_scratch.fallback_rows();
                {
                    let s = &mut *self.scratch;
                    let program = Self::row_program(&mut s.row_programs, pipe_idx)?;
                    program.ensure_identity(spec, digest, key_fields)?;
                    let native =
                        s.state
                            .native
                            .walk(decode_op, form, program.main_slots(), entries.len());
                    s.state.stats.native_calls += u64::from(native.is_some());
                    program.first_stage(
                        entries,
                        s.pools.chunk(pipe_idx, Slot::Source),
                        pre_masked,
                        Some(fb),
                        &mut s.row_table,
                        &mut s.decode_scratch,
                        &mut s.col_perm,
                        native.as_ref(),
                    )?;
                }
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

    /// The decode program slot of pipeline `pipe_idx`, sized when the run was prepared.
    fn row_program(programs: &mut [PipeProgram], pipe_idx: usize) -> Result<&mut PipeProgram> {
        programs.get_mut(pipe_idx).ok_or_else(|| {
            SagaxError::Execution("the run has no decode program for this pipeline".to_owned())
        })
    }

    fn try_native_layout_decode(
        &mut self,
        ld_fn: TaggedDecodeFn,
        entries: &[RowEntry<'_>],
        n_fields: usize,
    ) -> bool {
        let pipe_idx = self.scratch.state.pipeline_idx;
        self.scratch.native_decode_i64.resize(n_fields, 0);
        self.scratch.native_decode_valid.resize(n_fields, 0);
        let Some(helpers_ptr) = self.scratch.state.native.ctx().map(|c| c.helpers) else {
            return false;
        };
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
