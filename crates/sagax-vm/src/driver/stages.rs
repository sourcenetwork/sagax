//! Streaming stage execution, vectorized hash join probe, sparse packing, and zero-alloc sink feeding.

use sagax_core::{DataType, Dialect, ParamValue, Result, SagaxError, ScalarValue};
use sagax_data::ChunkArena;
use sagax_data::native::KernelClass;
use sagax_plan::{JoinKind, SinkMode, UnnestMode, tokenize_text};

use super::cursor::PendingHold;
use super::pools::Slot;
use super::sinks::{
    chunk_to_rows, chunk_to_rows_range, collect_leaves, eval_hash_join_over_table,
    fill_chunk_from_rows, unnest_col_type,
};
use super::{
    DriverCore, HostStepRequest, KeysRequest, PipeStageWait, RowSink, SinkStatus, Step,
    emit_one_slice,
};
use crate::bytecode::{BytecodeProgram, PipelineCode, PipelineSink, RegInst, StageOp};
use crate::interpreter::{
    eval_expr_chunk_with_tables, eval_expr_into, eval_filter_stage_with_scratch,
};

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
                    let wide = chunk.row_count;
                    for class in [KernelClass::FilterLoop, KernelClass::MultiFilter] {
                        self.scratch
                            .state
                            .native
                            .note_interpreted(*op_index, class, wide);
                    }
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
                    let re_intern = chunk.arena.capacity_bytes() > 0;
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
                        if limit >= 0 && self.limit_emitted >= limit as usize {
                            break;
                        }
                        if self.limit_seen >= offset {
                            self.scratch
                                .filter_scratch
                                .indices
                                .push(chunk.selection.get(pos));
                            self.limit_emitted += 1;
                        }
                        self.limit_seen += 1;
                    }
                    let kept_len = self.scratch.filter_scratch.indices.len();
                    chunk
                        .selection
                        .set_indices(&self.scratch.filter_scratch.indices);
                    self.scratch.state.record_op(*op_index, rows_in, kept_len);
                    if limit >= 0 && self.limit_emitted >= limit as usize {
                        self.source_eof = true;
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
                StageOp::HashJoinProbe {
                    op_index,
                    table_id,
                    left_keys,
                    on_filter,
                    right_schema,
                    kind,
                } => {
                    let chunk = self.scratch.pools.chunk(pipe_idx, cur);
                    let rows_in = chunk.active_len();
                    let mut eval_arena = self.scratch.mem.lend_arena()?;
                    let mut eval_keys = Vec::with_capacity(left_keys.len());
                    for lk in left_keys {
                        let key = eval_expr_chunk_with_tables(
                            lk,
                            chunk,
                            self.scratch.param_cache.args(self.params),
                            dialect,
                            &self.scratch.simd,
                            &mut eval_arena,
                            false,
                            &mut self.scratch.param_tables,
                        );
                        match key {
                            Ok(k) => eval_keys.push(k),
                            Err(e) => {
                                drop(eval_keys);
                                self.scratch.mem.reclaim_arena(eval_arena)?;
                                return Err(e);
                            }
                        }
                    }
                    let lrows = chunk_to_rows(chunk);
                    let mut probe_pairs = Vec::with_capacity(lrows.len());
                    for (pos, lrow) in lrows.into_iter().enumerate() {
                        let phys = chunk.selection.get(pos) as usize;
                        let key: Vec<ScalarValue> = eval_keys
                            .iter()
                            .map(|kv| unsafe { kv.get_scalar(phys) })
                            .collect();
                        probe_pairs.push((key, lrow));
                    }
                    drop(eval_keys);
                    self.scratch.mem.reclaim_arena(eval_arena)?;

                    let left_schema: Vec<DataType> =
                        chunk.columns.iter().map(|c| c.data_type.clone()).collect();
                    let mut combined_schema = left_schema.clone();
                    if matches!(
                        *kind,
                        JoinKind::Inner | JoinKind::Left | JoinKind::Right | JoinKind::Full
                    ) {
                        combined_schema.extend(right_schema.iter().cloned());
                    }

                    let table = self.join_tables[*table_id as usize]
                        .as_mut()
                        .ok_or_else(|| {
                            SagaxError::Execution("missing HashJoin build table".to_owned())
                        })?;
                    if table.is_spilled() {
                        for (key, lrow) in probe_pairs {
                            table.spill_probe_row(key, lrow)?;
                        }
                        self.scratch.state.record_op(*op_index, rows_in, 0);
                        return Ok(None);
                    }

                    let mut join_arena = self.scratch.mem.lend_arena()?;
                    let joined = eval_hash_join_over_table(
                        table,
                        &probe_pairs,
                        on_filter.as_ref(),
                        *kind,
                        &left_schema,
                        right_schema,
                        self.scratch.param_cache.args(self.params),
                        dialect,
                        &self.scratch.simd,
                        &mut self.scratch.param_tables,
                        &mut self.scratch.join,
                        &mut join_arena,
                        &mut self.scratch.join_on_chunk,
                    );
                    self.scratch.mem.reclaim_arena(join_arena)?;
                    let (hits, misses) = joined?;
                    let out_rows = core::mem::take(&mut self.scratch.join.out_rows);
                    self.scratch.state.record_probe(*op_index, hits, misses);
                    self.scratch
                        .state
                        .record_op(*op_index, rows_in, out_rows.len());
                    // vertexia: ceiling is one owned row vector per output row; upgrade is for the stage to
                    // hand over columns of views instead of rows.
                    let out = self.scratch.pools.chunk(pipe_idx, Slot::Stage(idx));
                    fill_chunk_from_rows(out, &out_rows, &combined_schema)?;
                    let mut out_rows = out_rows;
                    out_rows.clear();
                    self.scratch.join.out_rows = out_rows;
                    cur = Slot::Stage(idx);
                    if out.selection.is_empty() {
                        return Ok(None);
                    }
                }
                StageOp::Unnest {
                    op_index,
                    col_idx,
                    mode,
                } => {
                    let chunk = self.scratch.pools.chunk(pipe_idx, cur);
                    let rows_in = chunk.active_len();
                    let mut schema: Vec<DataType> =
                        chunk.columns.iter().map(|c| c.data_type.clone()).collect();
                    schema[*col_idx as usize] =
                        unnest_col_type(*mode, &schema[*col_idx as usize]).into_owned();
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
                    // vertexia: ceiling is one owned row vector per output row; upgrade is for the stage to
                    // hand over columns of views instead of rows.
                    let out = self.scratch.pools.chunk(pipe_idx, Slot::Stage(idx));
                    fill_chunk_from_rows(out, &out_rows, &schema)?;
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
            }
            idx += 1;
        }

        self.feed_chunk_to_sink(prog, cur, hold, sink)
    }

    pub(super) fn continue_stages_from(
        &mut self,
        prog: &BytecodeProgram,
        start_stage: usize,
        rows: &[Vec<ScalarValue>],
        sink: &mut dyn RowSink,
    ) -> Result<Option<Step>> {
        let pipe_idx = self.scratch.state.pipeline_idx;
        fill_chunk_from_rows(
            self.scratch.pools.chunk(pipe_idx, Slot::Source),
            rows,
            &self.scratch.stage_schema[pipe_idx][start_stage],
        )?;
        self.run_chunk_through_stages(prog, Slot::Source, start_stage, false, sink)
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
        let chunk = core::mem::take(self.scratch.pools.chunk(pipe_idx, slot));
        let res = self.feed_blocking_sink_inner(&chunk, pipe_sink);
        *self.scratch.pools.chunk(pipe_idx, slot) = chunk;
        res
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
        // A host, the packer and a blocking sink read rows by position: they see indices, never bits.
        self.scratch
            .pools
            .chunk(pipe_idx, cur)
            .selection
            .ensure_indices();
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
        let cap = self.scratch.state.knobs.chunk_cap.max(1);
        let density = active as f64 / chunk.row_count.max(1) as f64;
        if density < self.scratch.state.knobs.compact_threshold {
            let arenas_hold_bytes = self.scratch.pools.arenas_hold_bytes(pipe_idx);
            let (src, pack) = self.scratch.pools.pair(pipe_idx, cur, Slot::Pack)?;
            if !self.scratch.pack_active {
                pack.reset_for_schema(
                    &self.scratch.stage_schema[pipe_idx][prog.pipelines[pipe_idx].stages.len()],
                    cap,
                );
                self.scratch.pack_active = true;
            }
            let rows_before = pack.row_count;
            src.compact_into(pack, false)?;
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
