//! Streaming stage execution, vectorized hash join probe, sparse packing, and zero-alloc sink feeding.

use sagax_core::{DataType, Result, SagaxError, ScalarValue};
use sagax_data::{ChunkArena, DataChunk};
use sagax_plan::{JoinKind, SinkMode, UnnestMode, tokenize_text};

use super::sinks::{
    chunk_to_rows, chunk_to_rows_range, collect_leaves, eval_hash_join_over_table, rows_to_chunk,
    schema_for_pipeline, unnest_col_type,
};
use super::{
    DriverCore, HostStepRequest, KeysRequest, PipeStageWait, RowSink, SinkStatus, Step,
    emit_one_slice,
};
use crate::bytecode::{BytecodeProgram, PipelineSink, RegInst, StageOp};
use crate::interpreter::{eval_expr_chunk_in_arena, eval_filter_stage_with_scratch};

impl DriverCore {
    pub(super) fn run_chunk_through_stages(
        &mut self,
        prog: &BytecodeProgram,
        mut chunk: DataChunk,
        start_stage: usize,
        budget_left: &mut usize,
        sink: &mut dyn RowSink,
    ) -> Result<Option<Step>> {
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
                    eval_filter_stage_with_scratch(
                        *op_index,
                        predicates,
                        &mut chunk,
                        &self.scratch.params,
                        &*self.dialect,
                        &self.simd,
                        &mut self.scratch.state,
                        &mut self.scratch.filter_scratch,
                        &mut self.scratch.param_tables,
                    )?;
                    if chunk.selection.is_empty() {
                        self.scratch.chunk = chunk;
                        self.scratch.chunk.reset();
                        return Ok(None);
                    }
                    let density = chunk.active_len() as f64 / chunk.row_count.max(1) as f64;
                    if density < self.scratch.state.knobs.compact_threshold && idx + 1 < stage_len {
                        self.scratch.schema_buf.clear();
                        self.scratch
                            .schema_buf
                            .extend(chunk.columns.iter().map(|c| c.data_type.clone()));
                        let mut compacted =
                            DataChunk::with_schema(&self.scratch.schema_buf, chunk.active_len());
                        chunk.compact_into(&mut compacted, true)?;
                        chunk = compacted;
                    }
                }
                StageOp::Project { op_index, exprs } => {
                    let rows_in = chunk.active_len();
                    let re_intern = chunk.arena.capacity_bytes() > 0;
                    self.scratch.schema_buf.clear();
                    self.scratch
                        .schema_buf
                        .extend(exprs.iter().map(|e| e.result_type.clone()));
                    self.scratch
                        .proj_chunk
                        .reset_for_schema(&self.scratch.schema_buf, chunk.row_count);
                    let mut next = core::mem::take(&mut self.scratch.proj_chunk);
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
                    for (ci, expr) in exprs.iter().enumerate() {
                        if self.scratch.proj_forward[ci] {
                            continue;
                        }
                        next.columns[ci] = eval_expr_chunk_in_arena(
                            expr,
                            &chunk,
                            &self.scratch.params,
                            &*self.dialect,
                            &self.simd,
                            &mut next.arena,
                            re_intern,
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
                    // Restore `chunk` into `proj_chunk` slot so allocations remain pooled cleanly.
                    self.scratch.proj_chunk = chunk;
                    chunk = next;
                    self.scratch
                        .state
                        .record_op(*op_index, rows_in, chunk.active_len());
                }
                StageOp::Limit {
                    op_index,
                    limit_param,
                    offset_param,
                } => {
                    let rows_in = chunk.active_len();
                    let limit = match self.scratch.params[*limit_param as usize] {
                        ScalarValue::Int64(v) => v,
                        _ => -1,
                    };
                    let offset = match self.scratch.params[*offset_param as usize] {
                        ScalarValue::Int64(v) => v.max(0) as usize,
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
                        self.scratch.chunk = chunk;
                        self.scratch.chunk.reset();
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
                    let rows = chunk_to_rows(&chunk);
                    let keys: Vec<ScalarValue> = rows
                        .iter()
                        .map(|r| r[*left_key_col as usize].clone())
                        .collect();
                    self.wait = PipeStageWait::WaitingKeysLookup {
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
                    let rows_in = chunk.active_len();
                    let mut eval_arena = ChunkArena::default();
                    let mut eval_keys = Vec::with_capacity(left_keys.len());
                    for lk in left_keys {
                        eval_keys.push(eval_expr_chunk_in_arena(
                            lk,
                            &chunk,
                            &self.scratch.params,
                            &*self.dialect,
                            &self.simd,
                            &mut eval_arena,
                            false,
                        )?);
                    }
                    let lrows = chunk_to_rows(&chunk);
                    let mut probe_pairs = Vec::with_capacity(lrows.len());
                    for (pos, lrow) in lrows.into_iter().enumerate() {
                        let phys = chunk.selection.get(pos) as usize;
                        let key: Vec<ScalarValue> = eval_keys
                            .iter()
                            .map(|kv| unsafe { kv.get_scalar(phys) })
                            .collect();
                        probe_pairs.push((key, lrow));
                    }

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

                    let (out_rows, hits, misses) = eval_hash_join_over_table(
                        table,
                        &probe_pairs,
                        on_filter.as_ref(),
                        *kind,
                        &left_schema,
                        right_schema,
                        &self.scratch.params,
                        &*self.dialect,
                        &self.simd,
                    )?;
                    self.scratch.state.record_probe(*op_index, hits, misses);
                    self.scratch
                        .state
                        .record_op(*op_index, rows_in, out_rows.len());
                    chunk = rows_to_chunk(&out_rows, &combined_schema)?;
                    if chunk.selection.is_empty() {
                        return Ok(None);
                    }
                }
                StageOp::Unnest {
                    op_index,
                    col_idx,
                    mode,
                } => {
                    let rows_in = chunk.active_len();
                    let mut schema: Vec<DataType> =
                        chunk.columns.iter().map(|c| c.data_type.clone()).collect();
                    schema[*col_idx as usize] = unnest_col_type(*mode, &schema[*col_idx as usize]);
                    let in_rows = chunk_to_rows(&chunk);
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
                    chunk = rows_to_chunk(&out_rows, &schema)?;
                    if chunk.selection.is_empty() {
                        return Ok(None);
                    }
                }
                StageOp::HostStep {
                    op_index, step_id, ..
                } => {
                    let rows = chunk_to_rows(&chunk);
                    self.wait = PipeStageWait::WaitingHostStep {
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

        self.feed_chunk_to_sink(prog, chunk, budget_left, sink)
    }

    pub(super) fn continue_stages_from(
        &mut self,
        prog: &BytecodeProgram,
        start_stage: usize,
        rows: Vec<Vec<ScalarValue>>,
        budget_left: &mut usize,
        sink: &mut dyn RowSink,
    ) -> Result<Option<Step>> {
        let pipe = &prog.pipelines[self.scratch.state.pipeline_idx];
        let schema = if start_stage == 0 {
            pipe.source.schema().to_vec()
        } else {
            schema_for_pipeline(pipe, start_stage)
        };
        let chunk = rows_to_chunk(&rows, &schema)?;
        self.run_chunk_through_stages(prog, chunk, start_stage, budget_left, sink)
    }

    pub(super) fn flush_packed_blocking_chunk(&mut self, prog: &BytecodeProgram) -> Result<()> {
        if !self.scratch.pack_active || self.scratch.pack_chunk.active_len() == 0 {
            self.scratch.pack_active = false;
            self.scratch.pack_chunk.reset();
            return Ok(());
        }
        let packed = core::mem::take(&mut self.scratch.pack_chunk);
        self.scratch.pack_active = false;
        let pipe_sink = &prog.pipelines[self.scratch.state.pipeline_idx].sink;
        self.feed_blocking_sink_inner(&packed, pipe_sink)?;
        self.scratch.pack_chunk = packed;
        self.scratch.pack_chunk.reset();
        Ok(())
    }

    fn feed_chunk_to_sink(
        &mut self,
        prog: &BytecodeProgram,
        chunk: DataChunk,
        budget_left: &mut usize,
        sink: &mut dyn RowSink,
    ) -> Result<Option<Step>> {
        let pipe_idx = self.scratch.state.pipeline_idx;
        let pipe_sink = &prog.pipelines[pipe_idx].sink;
        if let &PipelineSink::Emit { mode } = pipe_sink {
            let is_nested = prog.pipelines[pipe_idx].output_schema.last().is_some_and(
                |t| matches!(t, DataType::List(inner) if matches!(**inner, DataType::Tuple(_))),
            );
            let active_len = chunk.selection.len();
            if !is_nested
                && mode == SinkMode::Rows
                && active_len <= *budget_left
                && let Some(emitted) = sink.emit_chunk(&chunk)?
            {
                if emitted > active_len {
                    return Err(SagaxError::Protocol(
                        "sink accepted more rows than the chunk holds".to_owned(),
                    ));
                }
                *budget_left -= emitted;
                self.scratch.state.stats.total_rows_out += emitted as u64;
                if emitted < active_len {
                    let pending_rows = chunk_to_rows_range(&chunk, emitted);
                    self.wait = PipeStageWait::DrainingEmit {
                        pending_rows,
                        offset: 0,
                        mode,
                        is_nested,
                    };
                    self.scratch.chunk = chunk;
                    self.scratch.chunk.reset();
                    return Ok(Some(Step::Yield));
                }
                self.scratch.chunk = chunk;
                self.scratch.chunk.reset();
                return Ok(None);
            }
            for pos in 0..active_len {
                if *budget_left == 0 {
                    let pending_rows = chunk_to_rows_range(&chunk, pos);
                    self.wait = PipeStageWait::DrainingEmit {
                        pending_rows,
                        offset: 0,
                        mode,
                        is_nested,
                    };
                    self.scratch.chunk = chunk;
                    self.scratch.chunk.reset();
                    return Ok(Some(Step::Yield));
                }
                let phys = chunk.selection.get(pos) as usize;
                self.scratch.emit_row_buf.clear();
                for col in &chunk.columns {
                    self.scratch
                        .emit_row_buf
                        .push(unsafe { col.get_scalar(phys) });
                }
                let status = emit_one_slice(sink, &self.scratch.emit_row_buf, mode, is_nested)?;
                *budget_left -= 1;
                self.scratch.state.stats.total_rows_out += 1;
                if status == SinkStatus::Full {
                    let pending_rows = chunk_to_rows_range(&chunk, pos + 1);
                    self.wait = PipeStageWait::DrainingEmit {
                        pending_rows,
                        offset: 0,
                        mode,
                        is_nested,
                    };
                    self.scratch.chunk = chunk;
                    self.scratch.chunk.reset();
                    return Ok(Some(Step::Yield));
                }
            }
            self.scratch.chunk = chunk;
            self.scratch.chunk.reset();
            return Ok(None);
        }

        // Cross-chunk sparse packing before blocking operators.
        let active = chunk.active_len();
        if active == 0 {
            return Ok(None);
        }
        let cap = self.scratch.state.knobs.chunk_cap.max(1);
        let density = active as f64 / chunk.row_count.max(1) as f64;
        if density < self.scratch.state.knobs.compact_threshold {
            if !self.scratch.pack_active {
                self.scratch.schema_buf.clear();
                self.scratch
                    .schema_buf
                    .extend(chunk.columns.iter().map(|c| c.data_type.clone()));
                self.scratch
                    .pack_chunk
                    .reset_for_schema(&self.scratch.schema_buf, cap);
                self.scratch.pack_active = true;
            }
            chunk.compact_into(&mut self.scratch.pack_chunk, true)?;
            if self.scratch.pack_chunk.row_count >= cap {
                self.flush_packed_blocking_chunk(prog)?;
            }
            return Ok(None);
        }
        if self.scratch.pack_active {
            self.flush_packed_blocking_chunk(prog)?;
        }
        let res = self.feed_blocking_sink_inner(&chunk, pipe_sink);
        self.scratch.chunk = chunk;
        self.scratch.chunk.reset();
        res.map(|()| None)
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
        match &prog.pipelines[self.scratch.state.pipeline_idx].stages[stage_idx] {
            StageOp::Filter { op_index, .. }
            | StageOp::Project { op_index, .. }
            | StageOp::Limit { op_index, .. }
            | StageOp::LookupJoin { op_index, .. }
            | StageOp::HashJoinProbe { op_index, .. }
            | StageOp::Unnest { op_index, .. }
            | StageOp::HostStep { op_index, .. } => *op_index,
        }
    }
}
