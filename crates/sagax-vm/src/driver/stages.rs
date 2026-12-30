//! Streaming stage execution, sparse packing, and zero-alloc sink feeding.

use sagax_core::{DataType, Dialect, ParamValue, Result, SagaxError, ScalarValue};
use sagax_plan::{SinkMode, UnnestMode, tokenize_text};

use super::cursor::PendingHold;
use super::pools::Slot;
use super::sinks::{chunk_to_rows, chunk_to_rows_range, collect_leaves, fill_chunk_from_rows};
use super::{
    DriverCore, HostStepRequest, KeysRequest, PipeStageWait, RowSink, SinkStatus, Step,
    emit_one_slice,
};
use crate::bytecode::{BytecodeProgram, PipelineCode, PipelineSink, RegInst, StageOp};
use crate::interpreter::{eval_expr_into, eval_filter_stage_with_scratch};

/// How a pipeline's rows reach the host sink.
#[derive(Clone, Copy)]
pub(super) struct EmitShape {
    pub(super) mode: SinkMode,
    pub(super) is_nested: bool,
}

/// The emission shape of `pipe`, or `None` when its sink is a blocking operator.
pub(super) fn emit_shape(pipe: &PipelineCode) -> Option<EmitShape> {
    let &PipelineSink::Emit { mode } = &pipe.sink else {
        return None;
    };
    let is_nested = pipe.output_schema.last().is_some_and(
        |t| matches!(t, DataType::List(inner) if matches!(**inner, DataType::Tuple(_))),
    );
    Some(EmitShape { mode, is_nested })
}

impl DriverCore<'_> {
    /// Run the chunk held in pool slot `cur` through stages `start_stage..`, then into the sink.
    /// Stages that keep the chunk leave it in `cur`; stages that produce a new chunk write the
    /// output slot of their own index and continue from there. With `hold`, a sink stop inside
    /// the chunk leaves it in its slot (see [`PendingHold`]) instead of copying its rest out.
    pub(super) fn run_chunk_through_stages(
        &mut self,
        prog: &BytecodeProgram,
        mut cur: Slot,
        start_stage: usize,
        hold: bool,
        skip_gate_stage: Option<usize>,
        sink: &mut dyn RowSink,
    ) -> Result<Option<Step>> {
        // Resolved once per chunk: a `Shared` deref branches on its variant.
        let dialect: &dyn Dialect = &*self.dialect;
        let pipe_idx = self.scratch.state.pipeline_idx;
        let stages = &prog.pipelines[pipe_idx].stages;
        let stage_len = stages.len();
        let mut idx = start_stage;
        while idx < stage_len {
            match &stages[idx] {
                StageOp::Filter {
                    op_index,
                    predicates,
                } => {
                    let chunk = self.scratch.pools.chunk(pipe_idx, cur);
                    // A chunk wide enough for a native filter entry is what a compile would
                    // speed up: the run may ask for one (a compare per stage call).
                    self.scratch
                        .state
                        .native
                        .note_filter_interpreted(*op_index, chunk.row_count);
                    eval_filter_stage_with_scratch(
                        *op_index,
                        predicates,
                        chunk,
                        self.scratch.param_cache.args(self.params),
                        dialect,
                        &self.scratch.simd,
                        &mut self.scratch.state,
                        &mut self.scratch.filter_scratch,
                        &mut self.scratch.param_tables,
                    )?;
                    if chunk.selection.is_empty() {
                        chunk.reset();
                        return Ok(None);
                    }
                    let density = chunk.active_len() as f64 / chunk.row_count.max(1) as f64;
                    if density < self.scratch.state.knobs.compact_threshold && idx + 1 < stage_len {
                        // The compacted chunk dies with the page, so long views stay in place.
                        let (src, dst) =
                            self.scratch.pools.pair(pipe_idx, cur, Slot::Stage(idx))?;
                        dst.reset_for_schema(
                            &self.scratch.stage_schema[pipe_idx][idx],
                            src.active_len(),
                        );
                        src.compact_into(dst, false)?;
                        cur = Slot::Stage(idx);
                    }
                }
                StageOp::Project { op_index, exprs } => {
                    let (chunk, next) = self.scratch.pools.pair(pipe_idx, cur, Slot::Stage(idx))?;
                    let rows_in = chunk.active_len();
                    // Pooled stage chunks stay intact until the entire chunk finishes (and sparse
                    // packing flushes via `arenas_hold_bytes` across every stage slot), so plain
                    // `LoadCol` columns can forward without re-interning into `next.arena`.
                    let re_intern = false;
                    // The declared schema is each expression's `result_type`, which the verifier
                    // ties to its result register, and a forwarded `LoadCol` register to the input
                    // column's type (`verify_expr`, `def_reg`), once per program.
                    next.reset_for_schema(
                        &self.scratch.stage_schema[pipe_idx][idx + 1],
                        chunk.row_count,
                    );
                    next.row_count = chunk.row_count;
                    next.selection.set_indices(&[]);
                    if chunk.selection.is_flat() {
                        next.selection.reset_flat(chunk.row_count);
                    } else if let Some(words) = chunk.selection.bitmap_words() {
                        next.selection.set_from_bitmap(words, chunk.row_count);
                    } else if let Some(indices) = chunk.selection.indices() {
                        next.selection.set_indices(indices);
                    }

                    // Fast zero-alloc column forward when an expression is plain `LoadCol(c)`.
                    // Claim first, evaluate the rest against the intact input, then move: a
                    // forwarded column may be read again by a later expression.
                    self.scratch.proj_moved_from.clear();
                    self.scratch
                        .proj_moved_from
                        .resize(chunk.columns.len(), false);
                    self.scratch.proj_forward.clear();
                    self.scratch.proj_forward.resize(exprs.len(), false);
                    for (ci, expr) in exprs.iter().enumerate() {
                        if let [RegInst::LoadCol { dst, col }] = expr.insts.as_slice()
                            && *dst == expr.result_reg
                            && !re_intern
                            && let Some(used_flag) =
                                self.scratch.proj_moved_from.get_mut(*col as usize)
                            && !*used_flag
                        {
                            *used_flag = true;
                            self.scratch.proj_forward[ci] = true;
                        }
                    }
                    let slots = self
                        .scratch
                        .filter_scratch
                        .pool
                        .exprs(*op_index, exprs.len());
                    for (ci, expr) in exprs.iter().enumerate() {
                        if self.scratch.proj_forward[ci] {
                            continue;
                        }
                        eval_expr_into(
                            expr,
                            chunk,
                            self.scratch.param_cache.args(self.params),
                            dialect,
                            &self.scratch.simd,
                            &mut slots[ci],
                            &mut self.scratch.param_tables,
                            &mut next.arena,
                            re_intern,
                            &mut next.columns[ci],
                        )?;
                    }
                    for (ci, expr) in exprs.iter().enumerate() {
                        if let [RegInst::LoadCol { col, .. }] = expr.insts.as_slice()
                            && self.scratch.proj_forward[ci]
                        {
                            core::mem::swap(
                                &mut next.columns[ci],
                                &mut chunk.columns[*col as usize],
                            );
                        }
                    }
                    let rows_out = next.active_len();
                    cur = Slot::Stage(idx);
                    self.scratch.state.record_op(*op_index, rows_in, rows_out);
                }
                StageOp::Limit {
                    op_index,
                    limit_param,
                    offset_param,
                } => {
                    let stages_len = prog.pipelines[pipe_idx].stages.len();
                    if self.scratch.limit_counts.len() < stages_len {
                        self.scratch.limit_counts.resize(stages_len, (0, 0))?;
                    }
                    let (mut seen, mut emitted) = self.scratch.limit_counts.as_slice()[idx];
                    let chunk = self.scratch.pools.chunk(pipe_idx, cur);
                    let rows_in = chunk.active_len();
                    let limit = match self.params[*limit_param as usize] {
                        ParamValue::Int64(v) => v,
                        _ => -1,
                    };
                    let offset = match self.params[*offset_param as usize] {
                        ParamValue::Int64(v) => v.max(0) as usize,
                        _ => 0,
                    };
                    self.scratch.filter_scratch.indices.clear();
                    for pos in 0..chunk.selection.len() {
                        if limit >= 0 && emitted >= limit as usize {
                            break;
                        }
                        if seen >= offset {
                            self.scratch
                                .filter_scratch
                                .indices
                                .push(chunk.selection.get(pos));
                            emitted += 1;
                        }
                        seen += 1;
                    }
                    self.scratch.limit_counts.as_mut_slice()[idx] = (seen, emitted);
                    let kept_len = self.scratch.filter_scratch.indices.len();
                    chunk
                        .selection
                        .set_indices(&self.scratch.filter_scratch.indices);
                    self.scratch.state.record_op(*op_index, rows_in, kept_len);
                    if limit >= 0 && emitted >= limit as usize {
                        self.source_eof = true;
                        self.limit_stopped_at =
                            Some(self.limit_stopped_at.map_or(idx, |prev| prev.max(idx)));
                        self.pending_chunks
                            .retain(|(_, start_stage)| *start_stage > idx);
                        if let Some(c) = self.scratch.cursor.as_mut() {
                            c.next_row = c.end;
                            c.held = None;
                        }
                        self.scratch.join.holds.retain(|h| h.stage >= idx);
                    }
                    if chunk.selection.is_empty() {
                        chunk.reset();
                        return Ok(None);
                    }
                }
                StageOp::LookupJoin {
                    right_collection,
                    left_key_col,
                    right_projection,
                    kind,
                    ..
                } => {
                    let rows = chunk_to_rows(self.scratch.pools.chunk(pipe_idx, cur));
                    let keys: Vec<ScalarValue> = rows
                        .iter()
                        .map(|r| r[*left_key_col as usize].clone())
                        .collect();
                    self.scratch.wait = PipeStageWait::WaitingKeysLookup {
                        left_rows: rows,
                        left_key_col: *left_key_col,
                        kind: *kind,
                        stage_idx: idx,
                    };
                    self.scratch.state.stats.steps_requested += 1;
                    return Ok(Some(Step::NeedKeys(KeysRequest {
                        collection: *right_collection,
                        keys,
                        projection: right_projection.clone(),
                    })));
                }
                StageOp::HashJoinProbe { .. } => {
                    // The probe writes its output into the slot of its own stage and runs the
                    // stages after it itself, a chunk at a time, so it ends this walk.
                    return self.run_join_stage(prog, idx, cur, hold, None, sink);
                }
                StageOp::Unnest {
                    op_index,
                    col_idx,
                    mode,
                } => {
                    let chunk = self.scratch.pools.chunk(pipe_idx, cur);
                    let rows_in = chunk.active_len();
                    let in_rows = chunk_to_rows(chunk);
                    let mut out_rows = Vec::new();
                    for row in in_rows {
                        match (*mode, &row[*col_idx as usize]) {
                            (UnnestMode::List, ScalarValue::List(items)) => {
                                for item in items {
                                    let mut r = row.clone();
                                    r[*col_idx as usize] = item.clone();
                                    out_rows.push(r);
                                }
                            }
                            (UnnestMode::JsonLeaves, ScalarValue::Json(j)) => {
                                let mut leaves = Vec::new();
                                collect_leaves(j, &mut leaves);
                                for leaf in leaves {
                                    let mut r = row.clone();
                                    r[*col_idx as usize] = ScalarValue::Json(leaf);
                                    out_rows.push(r);
                                }
                            }
                            (UnnestMode::Tokens, ScalarValue::String(s)) => {
                                for tok in tokenize_text(s) {
                                    let mut r = row.clone();
                                    r[*col_idx as usize] = ScalarValue::String(tok);
                                    out_rows.push(r);
                                }
                            }
                            (UnnestMode::Tokens, ScalarValue::List(items)) => {
                                for item in items {
                                    if let ScalarValue::String(s) = item {
                                        for tok in tokenize_text(s) {
                                            let mut r = row.clone();
                                            r[*col_idx as usize] = ScalarValue::String(tok);
                                            out_rows.push(r);
                                        }
                                    }
                                }
                            }
                            (UnnestMode::Tokens, ScalarValue::Json(j)) => {
                                let mut leaves = Vec::new();
                                collect_leaves(j, &mut leaves);
                                for leaf in leaves {
                                    if let sagax_core::JsonValue::String(s) = leaf {
                                        for tok in tokenize_text(&s) {
                                            let mut r = row.clone();
                                            r[*col_idx as usize] = ScalarValue::String(tok);
                                            out_rows.push(r);
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                    self.scratch
                        .state
                        .record_op(*op_index, rows_in, out_rows.len());
                    // A fan-out wider than one chunk goes on a chunk at a time, the rest parked
                    // (see `run_stage_rows`).
                    // vertexia: ceiling is one owned row vector per output row; upgrade is for the stage to
                    // hand over columns of views instead of rows.
                    if out_rows.len() > self.chunk_cap() {
                        return self.run_stage_rows(prog, idx, out_rows.into_iter(), sink);
                    }
                    let out = self.scratch.pools.chunk(pipe_idx, Slot::Stage(idx));
                    fill_chunk_from_rows(
                        out,
                        &out_rows,
                        &self.scratch.stage_schema[pipe_idx][idx + 1],
                    )?;
                    cur = Slot::Stage(idx);
                    if out.selection.is_empty() {
                        return Ok(None);
                    }
                }
                StageOp::HostStep {
                    op_index, step_id, ..
                } => {
                    let rows = chunk_to_rows(self.scratch.pools.chunk(pipe_idx, cur));
                    self.scratch.wait = PipeStageWait::WaitingHostStep {
                        op_index: *op_index,
                        base_rows: rows.clone(),
                        stage_idx: idx,
                    };
                    self.scratch.state.stats.steps_requested += 1;
                    return Ok(Some(Step::Host(HostStepRequest {
                        step_id: *step_id,
                        rows,
                    })));
                }
                StageOp::AccessGate { op_index, id_col } => {
                    if self.access_mode != super::AccessGateMode::AllowAll
                        && skip_gate_stage != Some(idx)
                    {
                        return Self::run_access_gate_stage(
                            &mut self.scratch,
                            self.access_mode,
                            super::stage_resume::AccessGateCall {
                                pipe_idx,
                                cur,
                                stage_idx: idx,
                                op_index: *op_index,
                                id_col: *id_col,
                                skip_gate_stage,
                            },
                        );
                    }
                }
            }
            idx += 1;
        }

        self.feed_chunk_to_sink(prog, cur, hold, sink)
    }

    /// Run the owned `rows`, the output of stage `idx`, through the stages after it. The rows go on
    /// a chunk at a time, none above `chunk_cap` rows, in the pool slot of stage `idx` (a probe
    /// parked inside a chunk may still read the source's, and the stage wrote nothing to its own).
    /// The chunks hold owned values only, so nothing in them points into the host's input.
    ///
    /// Each chunk is charged to the call's allowance. When the call has none left or a stage after
    /// stops, the rows not yet sent are parked as a hold of stage `idx` and the next call goes on
    /// with them first, before any chunk enters the stage: a fan-out wider than the cap never
    /// makes a chunk wider than it.
    pub(super) fn run_stage_rows(
        &mut self,
        prog: &BytecodeProgram,
        idx: usize,
        rows: std::vec::IntoIter<Vec<ScalarValue>>,
        sink: &mut dyn RowSink,
    ) -> Result<Option<Step>> {
        let outer = core::mem::replace(&mut self.scratch.join.bound, false);
        let res = self.send_stage_rows(prog, idx, rows, sink);
        self.scratch.join.bound = outer;
        res
    }

    fn send_stage_rows(
        &mut self,
        prog: &BytecodeProgram,
        idx: usize,
        mut rows: std::vec::IntoIter<Vec<ScalarValue>>,
        sink: &mut dyn RowSink,
    ) -> Result<Option<Step>> {
        let pipe_idx = self.scratch.state.pipeline_idx;
        let cap = self.chunk_cap();
        while rows.len() > 0 {
            let n = cap.min(rows.len());
            let filled = fill_chunk_from_rows(
                self.scratch.pools.chunk(pipe_idx, Slot::Stage(idx)),
                &rows.as_slice()[..n],
                &self.scratch.stage_schema[pipe_idx][idx + 1],
            );
            rows.by_ref().take(n).for_each(drop);
            filled?;
            let allowance = &mut self.scratch.join.allowance;
            *allowance = allowance.saturating_sub(n);
            let step =
                self.run_chunk_through_stages(prog, Slot::Stage(idx), idx + 1, false, None, sink)?;
            if self.stage_stopped_by_limit(idx) {
                return Ok(step);
            }
            if rows.len() == 0 {
                return Ok(step);
            }
            if step.is_some() || self.scratch.join.allowance == 0 {
                self.park_rows(idx, rows);
                return Ok(step.or(Some(Step::Yield)));
            }
        }
        Ok(None)
    }

    /// Feed the pooled chunk in `slot` to the blocking sink of pipeline `pipe_idx`. The sink
    /// borrows the whole core, so the slot is lent out for the call and restored on every path;
    /// an empty chunk owns no memory, so nothing is allocated.
    fn feed_slot_to_blocking_sink(
        &mut self,
        pipe_idx: usize,
        slot: Slot,
        pipe_sink: &PipelineSink,
    ) -> Result<()> {
        let cap = self.chunk_cap();
        let mut chunk = core::mem::take(self.scratch.pools.chunk(pipe_idx, slot));
        debug_assert!(
            chunk.row_count <= cap && chunk.active_len() <= cap,
            "blocking sink chunk exceeded chunk_cap ({cap}): row_count={}, active={}",
            chunk.row_count,
            chunk.active_len()
        );
        let rows = chunk.row_count.max(chunk.active_len()) as u64;
        if rows > self.scratch.state.stats.max_blocking_chunk_rows {
            self.scratch.state.stats.max_blocking_chunk_rows = rows;
        }
        let res = if matches!(pipe_sink, PipelineSink::HashJoinBuild { .. }) {
            self.feed_join_build(&mut chunk, pipe_sink)
        } else {
            self.feed_blocking_sink_inner(&mut chunk, pipe_sink)
        };
        *self.scratch.pools.chunk(pipe_idx, slot) = chunk;
        res
    }

    /// Discard any buffered pack state without feeding it, ensuring borrowed input views from a
    /// failed call cannot outlive that call.
    pub(super) fn clear_pack(&mut self) {
        let pipe_idx = self.scratch.state.pipeline_idx;
        self.scratch.pack_active = false;
        self.scratch.pack_input_views = false;
        if pipe_idx < self.scratch.stage_schema.len() {
            self.scratch.pools.chunk(pipe_idx, Slot::Pack).reset();
        }
    }

    /// Hand the pack to its operator when one of its views points into the input the host
    /// may release once the call returns: the run calls this before the call returns, whatever
    /// the step.
    /// A pack of fixed values and inline views carries across inputs.
    pub(super) fn hand_on_pack(&mut self, prog: &BytecodeProgram) -> Result<()> {
        if self.scratch.pack_input_views {
            self.flush_packed_blocking_chunk(prog)?;
        }
        Ok(())
    }

    pub(super) fn flush_packed_blocking_chunk(&mut self, prog: &BytecodeProgram) -> Result<()> {
        let pipe_idx = self.scratch.state.pipeline_idx;
        let was_active = self.scratch.pack_active;
        self.scratch.pack_active = false;
        self.scratch.pack_input_views = false;
        if !was_active || self.scratch.pools.chunk(pipe_idx, Slot::Pack).active_len() == 0 {
            self.scratch.pools.chunk(pipe_idx, Slot::Pack).reset();
            return Ok(());
        }
        let pipe_sink = &prog.pipelines[pipe_idx].sink;
        let res = self.feed_slot_to_blocking_sink(pipe_idx, Slot::Pack, pipe_sink);
        self.scratch.pools.chunk(pipe_idx, Slot::Pack).reset();
        res
    }

    fn feed_chunk_to_sink(
        &mut self,
        prog: &BytecodeProgram,
        cur: Slot,
        hold: bool,
        sink: &mut dyn RowSink,
    ) -> Result<Option<Step>> {
        let pipe_idx = self.scratch.state.pipeline_idx;
        let pipe_sink = &prog.pipelines[pipe_idx].sink;
        let cap = self.chunk_cap();
        let chunk = self.scratch.pools.chunk(pipe_idx, cur);
        // Every stage emits at most `cap` rows per chunk, so none reaches here wider. A wider one
        // is refused, never read: a position past 65,535 would wrap in the selection.
        if chunk.row_count > cap {
            return Err(SagaxError::Execution(format!(
                "a chunk of {} rows is wider than the chunk cap of {cap}",
                chunk.row_count
            )));
        }
        // A host, the packer and a blocking sink read rows by position: they see indices, never bits.
        chunk.selection.ensure_indices();
        if let Some(shape) = emit_shape(&prog.pipelines[pipe_idx]) {
            let chunk = self.scratch.pools.chunk(pipe_idx, cur);
            let active_len = chunk.selection.len();
            if !shape.is_nested
                && shape.mode == SinkMode::Rows
                && let Some(emitted) = sink.emit_chunk(chunk)?
            {
                if emitted > active_len {
                    return Err(SagaxError::Protocol(
                        "sink accepted more rows than the chunk holds".to_owned(),
                    ));
                }
                self.scratch.state.stats.total_rows_out += emitted as u64;
                if emitted < active_len {
                    return Ok(Some(self.stop_emit(cur, emitted, shape, hold)));
                }
                return Ok(None);
            }
            return self.emit_rows_from(cur, 0, shape, hold, sink);
        }

        // Cross-chunk sparse packing before blocking operators. The pack moves fixed values and
        // 16-byte views and copies no value byte, so a long view in it points at the input the
        // host holds, or at a chunk arena of this pipeline that the next chunk resets.
        let chunk = self.scratch.pools.chunk(pipe_idx, cur);
        let active = chunk.active_len();
        if active == 0 {
            return Ok(None);
        }
        let density = active as f64 / chunk.row_count.max(1) as f64;
        if density < self.scratch.state.knobs.compact_threshold {
            // A blocking sink takes at most `cap` rows at once, so a pack this chunk would take past
            // it goes on first.
            if self.scratch.pack_active
                && self.scratch.pools.chunk(pipe_idx, Slot::Pack).row_count + active > cap
            {
                self.flush_packed_blocking_chunk(prog)?;
            }
            let arenas_hold_bytes = self.scratch.pools.arenas_hold_bytes(pipe_idx);
            let sink_schema =
                &self.scratch.stage_schema[pipe_idx][prog.pipelines[pipe_idx].stages.len()];
            let (src, pack) = self.scratch.pools.pair(pipe_idx, cur, Slot::Pack)?;
            if !self.scratch.pack_active {
                pack.reset_for_schema(sink_schema, cap);
                self.scratch.pack_active = true;
                self.scratch.pack_used = true;
            }
            let rows_before = pack.row_count;
            if let Err(err) = src.compact_into(pack, false) {
                pack.reset();
                self.scratch.pack_active = false;
                self.scratch.pack_input_views = false;
                return Err(err);
            }
            let long_view = pack
                .columns
                .iter()
                .any(|c| c.has_long_view_from(rows_before));
            let full = pack.row_count >= cap;
            if long_view {
                // A view into a chunk arena dies with the next chunk, so the pack goes on now;
                // one into the input lives until the host releases it (`hand_on_pack`).
                self.scratch.pack_input_views = !arenas_hold_bytes;
            }
            if full || (long_view && arenas_hold_bytes) {
                self.flush_packed_blocking_chunk(prog)?;
            }
            return Ok(None);
        }
        if self.scratch.pack_active {
            self.flush_packed_blocking_chunk(prog)?;
        }
        self.feed_slot_to_blocking_sink(pipe_idx, cur, pipe_sink)
            .map(|()| None)
    }

    /// Emit the rows of the chunk in `cur` from selection position `from` one by one, stopping at
    /// a full sink: the chunk's rows were charged to the budget when it was admitted.
    pub(super) fn emit_rows_from(
        &mut self,
        cur: Slot,
        from: usize,
        shape: EmitShape,
        hold: bool,
        sink: &mut dyn RowSink,
    ) -> Result<Option<Step>> {
        let pipe_idx = self.scratch.state.pipeline_idx;
        let scratch = &mut *self.scratch;
        let chunk = scratch.pools.chunk(pipe_idx, cur);
        // A resumed hold reaches here too: positions below are positions of the index form.
        chunk.selection.ensure_indices();
        let row_buf = &mut scratch.emit_row_buf;
        let stats = &mut scratch.state.stats;
        let mut stopped_at = None;
        for pos in from..chunk.selection.len() {
            let phys = chunk.selection.get(pos) as usize;
            row_buf.clear();
            for col in &chunk.columns {
                row_buf.push(unsafe { col.get_scalar(phys) });
            }
            let status = emit_one_slice(sink, row_buf, shape.mode, shape.is_nested)?;
            stats.total_rows_out += 1;
            if status == SinkStatus::Full {
                stopped_at = Some(pos + 1);
                break;
            }
        }
        Ok(stopped_at.map(|pos| self.stop_emit(cur, pos, shape, hold)))
    }

    /// Stop emitting the chunk in `cur` at selection position `pos`. With `hold` the chunk stays
    /// in its slot and is emitted from `pos` on the next call; otherwise its rest becomes owned
    /// rows that drain first on the next call.
    fn stop_emit(&mut self, cur: Slot, pos: usize, shape: EmitShape, hold: bool) -> Step {
        let pipe_idx = self.scratch.state.pipeline_idx;
        let chunk = self.scratch.pools.chunk(pipe_idx, cur);
        if hold {
            if pos < chunk.selection.len() {
                self.scratch.pending_hold = Some(PendingHold {
                    slot: cur,
                    emit_pos: pos,
                    stage: None,
                });
            }
        } else {
            // Contract P (layout/program.rs): pending rows outlive the call, so they own their values.
            self.scratch.wait = PipeStageWait::DrainingEmit {
                pending_rows: chunk_to_rows_range(chunk, pos),
                offset: 0,
                mode: shape.mode,
                is_nested: shape.is_nested,
            };
        }
        Step::Yield
    }

    pub(super) fn stage_lookup_right_width(
        &self,
        prog: &BytecodeProgram,
        stage_idx: usize,
    ) -> usize {
        match &prog.pipelines[self.scratch.state.pipeline_idx].stages[stage_idx] {
            StageOp::LookupJoin { right_schema, .. } => right_schema.len(),
            _ => 0,
        }
    }

    pub(super) fn stage_op_index(&self, prog: &BytecodeProgram, stage_idx: usize) -> u16 {
        prog.pipelines[self.scratch.state.pipeline_idx].stages[stage_idx].op_index()
    }
}
