//! Streaming stage execution and sink feeding for [`PipelineDriver`].

use sagax_core::{DataType, NullOrder, Result, SagaxError, ScalarValue, SortDir};
use sagax_data::{ChunkArena, DataChunk, SelectionVector};
use sagax_plan::{JoinKind, SinkMode, UnnestMode};

use super::{
    BlockingSinkState, HostStepRequest, KeysRequest, PipeStageWait, PipelineDriver, RowSink,
    SinkStatus, Step,
};
use crate::blocking::{HashableKey, encode_composite_sort_key};
use crate::bytecode::{PipelineSink, StageOp};
use crate::interpreter::{eval_expr_chunk_in_arena, eval_filter_stage};

impl PipelineDriver {
    pub(super) fn run_chunk_through_stages(
        &mut self,
        mut chunk: DataChunk,
        start_stage: usize,
        budget_left: &mut usize,
        sink: &mut dyn RowSink,
    ) -> Result<Option<Step>> {
        let stage_len = self.program.pipelines[self.state.pipeline_idx].stages.len();
        let mut idx = start_stage;
        while idx < stage_len {
            let stage = self.program.pipelines[self.state.pipeline_idx].stages[idx].clone();
            match stage {
                StageOp::Filter {
                    op_index,
                    predicates,
                } => {
                    eval_filter_stage(
                        op_index,
                        &predicates,
                        &mut chunk,
                        &self.params,
                        &*self.dialect,
                        &self.simd,
                        &mut self.state,
                    )?;
                    if chunk.selection.is_empty() {
                        return Ok(None);
                    }
                    // Compact sparse chunk before costly downstream stages.
                    let density = chunk.active_len() as f64 / chunk.row_count.max(1) as f64;
                    if density < self.state.knobs.compact_threshold && idx + 1 < stage_len {
                        let schema: Vec<DataType> =
                            chunk.columns.iter().map(|c| c.data_type.clone()).collect();
                        let mut compacted = DataChunk::with_schema(&schema, chunk.active_len());
                        chunk.compact_into(&mut compacted, true)?;
                        chunk = compacted;
                    }
                }
                StageOp::Project { op_index, exprs } => {
                    let rows_in = chunk.active_len();
                    let re_intern = chunk.arena.capacity_bytes() > 0;
                    let out_schema: Vec<DataType> =
                        exprs.iter().map(|e| e.result_type.clone()).collect();
                    let mut next = DataChunk::with_schema(&out_schema, chunk.row_count);
                    next.row_count = chunk.row_count;
                    next.selection = chunk.selection.clone();
                    for (ci, expr) in exprs.iter().enumerate() {
                        next.columns[ci] = eval_expr_chunk_in_arena(
                            expr,
                            &chunk,
                            &self.params,
                            &*self.dialect,
                            &self.simd,
                            &mut next.arena,
                            re_intern,
                        )?;
                    }
                    chunk = next;
                    self.state.record_op(op_index, rows_in, chunk.active_len());
                }
                StageOp::Limit {
                    op_index,
                    limit_param,
                    offset_param,
                } => {
                    let rows_in = chunk.active_len();
                    let limit = match self.params[limit_param as usize] {
                        ScalarValue::Int64(v) => v,
                        _ => -1,
                    };
                    let offset = match self.params[offset_param as usize] {
                        ScalarValue::Int64(v) => v.max(0) as usize,
                        _ => 0,
                    };
                    let mut kept = Vec::new();
                    for pos in 0..chunk.selection.len() {
                        if limit >= 0 && self.limit_emitted >= limit as usize {
                            break;
                        }
                        if self.limit_seen >= offset {
                            kept.push(chunk.selection.get(pos));
                            self.limit_emitted += 1;
                        }
                        self.limit_seen += 1;
                    }
                    chunk.selection.set_indices(&kept);
                    self.state.record_op(op_index, rows_in, kept.len());
                    if limit >= 0 && self.limit_emitted >= limit as usize {
                        self.source_eof = true;
                    }
                    if chunk.selection.is_empty() {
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
                        .map(|r| r[left_key_col as usize].clone())
                        .collect();
                    self.wait = PipeStageWait::WaitingKeysLookup {
                        left_rows: rows,
                        left_key_col,
                        kind,
                        stage_idx: idx,
                    };
                    self.state.stats.steps_requested += 1;
                    return Ok(Some(Step::NeedKeys(KeysRequest {
                        collection: right_collection,
                        keys,
                        projection: right_projection,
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
                    for lk in &left_keys {
                        eval_keys.push(eval_expr_chunk_in_arena(
                            lk,
                            &chunk,
                            &self.params,
                            &*self.dialect,
                            &self.simd,
                            &mut eval_arena,
                            false,
                        )?);
                    }
                    let lrows = chunk_to_rows(&chunk);
                    let mut combined_schema: Vec<DataType> =
                        chunk.columns.iter().map(|c| c.data_type.clone()).collect();
                    if matches!(
                        kind,
                        JoinKind::Inner | JoinKind::Left | JoinKind::Right | JoinKind::Full
                    ) {
                        combined_schema.extend(right_schema.iter().cloned());
                    }
                    let mut out_rows = Vec::new();
                    let mut hits = 0usize;
                    let mut misses = 0usize;
                    let table = self.join_tables[table_id as usize]
                        .as_ref()
                        .ok_or_else(|| {
                            SagaxError::Execution("missing HashJoin build table".to_owned())
                        })?;

                    for (pos, lrow) in lrows.into_iter().enumerate() {
                        let phys = chunk.selection.get(pos) as usize;
                        let key: Vec<ScalarValue> = eval_keys
                            .iter()
                            .map(|kv| unsafe { kv.get_scalar(phys) })
                            .collect();
                        let candidates = table.probe(&key);
                        let mut matched = Vec::new();
                        for rrow in candidates {
                            let mut combined = lrow.clone();
                            combined.extend(rrow.iter().cloned());
                            if let Some(on) = &on_filter {
                                let tmp_schema: Vec<DataType> = chunk
                                    .columns
                                    .iter()
                                    .map(|c| c.data_type.clone())
                                    .chain(right_schema.iter().cloned())
                                    .collect();
                                let tmp_chunk = rows_to_chunk(&[combined.clone()], &tmp_schema)?;
                                let fv = eval_expr_chunk_in_arena(
                                    on,
                                    &tmp_chunk,
                                    &self.params,
                                    &*self.dialect,
                                    &self.simd,
                                    &mut eval_arena,
                                    false,
                                )?;
                                if !matches!(unsafe { fv.get_scalar(0) }, ScalarValue::Bool(true)) {
                                    continue;
                                }
                            }
                            matched.push(combined);
                        }
                        if matched.is_empty() {
                            misses += 1;
                        } else {
                            hits += 1;
                        }
                        match kind {
                            JoinKind::Inner | JoinKind::Right => out_rows.extend(matched),
                            JoinKind::Left | JoinKind::Full => {
                                if matched.is_empty() {
                                    let mut combined = lrow;
                                    combined.resize(
                                        combined.len() + table.right_width(),
                                        ScalarValue::Null,
                                    );
                                    out_rows.push(combined);
                                } else {
                                    out_rows.extend(matched);
                                }
                            }
                            JoinKind::Semi => {
                                if !matched.is_empty() {
                                    out_rows.push(lrow);
                                }
                            }
                            JoinKind::Anti => {
                                if matched.is_empty() {
                                    out_rows.push(lrow);
                                }
                            }
                        }
                    }
                    self.state.record_probe(op_index, hits, misses);
                    self.state.record_op(op_index, rows_in, out_rows.len());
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
                    schema[col_idx as usize] = match &schema[col_idx as usize] {
                        DataType::List(inner) => (**inner).clone(),
                        DataType::Json => DataType::Json,
                        _ => DataType::Null,
                    };
                    let in_rows = chunk_to_rows(&chunk);
                    let mut out_rows = Vec::new();
                    for row in in_rows {
                        match (mode, &row[col_idx as usize]) {
                            (UnnestMode::List, ScalarValue::List(items)) => {
                                for item in items {
                                    let mut r = row.clone();
                                    r[col_idx as usize] = item.clone();
                                    out_rows.push(r);
                                }
                            }
                            (UnnestMode::JsonLeaves, ScalarValue::Json(j)) => {
                                let mut leaves = Vec::new();
                                collect_leaves(j, &mut leaves);
                                for leaf in leaves {
                                    let mut r = row.clone();
                                    r[col_idx as usize] = ScalarValue::Json(leaf);
                                    out_rows.push(r);
                                }
                            }
                            _ => {}
                        }
                    }
                    self.state.record_op(op_index, rows_in, out_rows.len());
                    chunk = rows_to_chunk(&out_rows, &schema)?;
                    if chunk.selection.is_empty() {
                        return Ok(None);
                    }
                }
                StageOp::HostStep { step_id, .. } => {
                    let rows = chunk_to_rows(&chunk);
                    self.wait = PipeStageWait::WaitingHostStep {
                        base_rows: rows.clone(),
                        stage_idx: idx,
                    };
                    self.state.stats.steps_requested += 1;
                    return Ok(Some(Step::Host(HostStepRequest { step_id, rows })));
                }
            }
            idx += 1;
        }
        self.feed_chunk_to_sink(&chunk, budget_left, sink)
    }

    pub(super) fn continue_stages_from(
        &mut self,
        start_stage: usize,
        rows: Vec<Vec<ScalarValue>>,
        budget_left: &mut usize,
        sink: &mut dyn RowSink,
    ) -> Result<Option<Step>> {
        let pipe = &self.program.pipelines[self.state.pipeline_idx];
        let schema = if start_stage == 0 {
            pipe.source.schema().to_vec()
        } else {
            self.schema_before_stage(start_stage)
        };
        let chunk = rows_to_chunk(&rows, &schema)?;
        self.run_chunk_through_stages(chunk, start_stage, budget_left, sink)
    }

    pub(super) fn schema_before_stage(&self, stage_idx: usize) -> Vec<DataType> {
        let pipe = &self.program.pipelines[self.state.pipeline_idx];
        let mut schema = pipe.source.schema().to_vec();
        for st in pipe.stages.iter().take(stage_idx) {
            match st {
                StageOp::Filter { .. } | StageOp::Limit { .. } => {}
                StageOp::Project { exprs, .. } => {
                    schema = exprs.iter().map(|e| e.result_type.clone()).collect();
                }
                StageOp::LookupJoin {
                    right_schema, kind, ..
                }
                | StageOp::HashJoinProbe {
                    right_schema, kind, ..
                } => {
                    if matches!(
                        kind,
                        JoinKind::Inner | JoinKind::Left | JoinKind::Right | JoinKind::Full
                    ) {
                        schema.extend(right_schema.iter().cloned());
                    }
                }
                StageOp::Unnest { col_idx, .. } => {
                    schema[*col_idx as usize] = match &schema[*col_idx as usize] {
                        DataType::List(inner) => (**inner).clone(),
                        DataType::Json => DataType::Json,
                        other => other.clone(),
                    };
                }
                StageOp::HostStep { output_cols, .. } => {
                    schema.extend(output_cols.iter().cloned());
                }
            }
        }
        schema
    }

    pub(super) fn feed_chunk_to_sink(
        &mut self,
        chunk: &DataChunk,
        budget_left: &mut usize,
        sink: &mut dyn RowSink,
    ) -> Result<Option<Step>> {
        let pipe_sink = self.program.pipelines[self.state.pipeline_idx].sink.clone();
        match pipe_sink {
            PipelineSink::Emit { mode } => {
                let rows = chunk_to_rows(chunk);
                let mut emitted = 0usize;
                for (idx, row) in rows.iter().enumerate() {
                    if *budget_left == 0 {
                        self.wait = PipeStageWait::DrainingEmit {
                            pending_rows: rows,
                            offset: idx,
                        };
                        return Ok(Some(Step::Yield));
                    }
                    let status = match mode {
                        SinkMode::Rows | SinkMode::IndexKeys => sink.emit_row(row)?,
                        SinkMode::DocIds => {
                            let id = row.first().cloned().unwrap_or(ScalarValue::Null);
                            sink.emit_row(&[id])?
                        }
                    };
                    *budget_left -= 1;
                    self.state.stats.total_rows_out += 1;
                    emitted += 1;
                    if status == SinkStatus::Full {
                        self.wait = PipeStageWait::DrainingEmit {
                            pending_rows: rows,
                            offset: idx + 1,
                        };
                        return Ok(Some(Step::Yield));
                    }
                }
                let _ = emitted;
                Ok(None)
            }
            PipelineSink::Sort { keys, .. } => {
                let mut eval_arena = ChunkArena::default();
                let mut key_cols = Vec::with_capacity(keys.len());
                for k in &keys {
                    key_cols.push(eval_expr_chunk_in_arena(
                        &k.expr,
                        chunk,
                        &self.params,
                        &*self.dialect,
                        &self.simd,
                        &mut eval_arena,
                        false,
                    )?);
                }
                let rows = chunk_to_rows(chunk);
                let Some(BlockingSinkState::Sort(sorter, specs)) = &mut self.active_sink else {
                    return Err(SagaxError::Execution("missing Sort state".to_owned()));
                };
                let mut key_buf = Vec::new();
                for (pos, row) in rows.into_iter().enumerate() {
                    let phys = chunk.selection.get(pos) as usize;
                    let kvals: Vec<ScalarValue> = key_cols
                        .iter()
                        .map(|kv| unsafe { kv.get_scalar(phys) })
                        .collect();
                    encode_composite_sort_key(&kvals, specs, &mut key_buf);
                    sorter.push(key_buf.clone(), row)?;
                }
                Ok(None)
            }
            PipelineSink::TopK { keys, .. } => {
                let mut eval_arena = ChunkArena::default();
                let mut key_cols = Vec::with_capacity(keys.len());
                for k in &keys {
                    key_cols.push(eval_expr_chunk_in_arena(
                        &k.expr,
                        chunk,
                        &self.params,
                        &*self.dialect,
                        &self.simd,
                        &mut eval_arena,
                        false,
                    )?);
                }
                let rows = chunk_to_rows(chunk);
                let Some(BlockingSinkState::TopK(topk, specs)) = &mut self.active_sink else {
                    return Err(SagaxError::Execution("missing TopK state".to_owned()));
                };
                let mut key_buf = Vec::new();
                for (pos, row) in rows.into_iter().enumerate() {
                    let phys = chunk.selection.get(pos) as usize;
                    let kvals: Vec<ScalarValue> = key_cols
                        .iter()
                        .map(|kv| unsafe { kv.get_scalar(phys) })
                        .collect();
                    encode_composite_sort_key(&kvals, specs, &mut key_buf);
                    topk.push(key_buf.clone(), row);
                }
                Ok(None)
            }
            PipelineSink::Aggregate {
                group_by,
                aggs,
                keep_group_members,
                ..
            } => {
                let mut eval_arena = ChunkArena::default();
                let mut gcols = Vec::with_capacity(group_by.len());
                for g in &group_by {
                    gcols.push(eval_expr_chunk_in_arena(
                        g,
                        chunk,
                        &self.params,
                        &*self.dialect,
                        &self.simd,
                        &mut eval_arena,
                        false,
                    )?);
                }
                let mut acols = Vec::with_capacity(aggs.len());
                for agg in &aggs {
                    let expr_col = agg
                        .expr
                        .as_ref()
                        .map(|e| {
                            eval_expr_chunk_in_arena(
                                e,
                                chunk,
                                &self.params,
                                &*self.dialect,
                                &self.simd,
                                &mut eval_arena,
                                false,
                            )
                        })
                        .transpose()?;
                    let filt_col = agg
                        .filter
                        .as_ref()
                        .map(|f| {
                            eval_expr_chunk_in_arena(
                                f,
                                chunk,
                                &self.params,
                                &*self.dialect,
                                &self.simd,
                                &mut eval_arena,
                                false,
                            )
                        })
                        .transpose()?;
                    acols.push((expr_col, filt_col));
                }
                let full_rows = if keep_group_members {
                    Some(chunk_to_rows(chunk))
                } else {
                    None
                };
                let Some(BlockingSinkState::Aggregate(agg_state)) = &mut self.active_sink else {
                    return Err(SagaxError::Execution("missing Aggregate state".to_owned()));
                };
                for pos in 0..chunk.selection.len() {
                    let phys = chunk.selection.get(pos) as usize;
                    let key: Vec<ScalarValue> = gcols
                        .iter()
                        .map(|gc| unsafe { gc.get_scalar(phys) })
                        .collect();
                    let mut agg_inputs = Vec::with_capacity(acols.len());
                    for (expr_c, filt_c) in &acols {
                        let pass = filt_c.as_ref().is_none_or(|fc| {
                            matches!(unsafe { fc.get_scalar(phys) }, ScalarValue::Bool(true))
                        });
                        if !pass {
                            agg_inputs.push(None);
                        } else if let Some(ec) = expr_c {
                            agg_inputs.push(Some(unsafe { ec.get_scalar(phys) }));
                        } else {
                            agg_inputs.push(Some(ScalarValue::Int64(1)));
                        }
                    }
                    let fr = full_rows.as_ref().map(|r| r[pos].clone());
                    agg_state.push(key, &agg_inputs, fr, &*self.dialect)?;
                }
                Ok(None)
            }
            PipelineSink::HashJoinBuild { right_keys, .. } => {
                let mut eval_arena = ChunkArena::default();
                let mut kcols = Vec::with_capacity(right_keys.len());
                for rk in &right_keys {
                    kcols.push(eval_expr_chunk_in_arena(
                        rk,
                        chunk,
                        &self.params,
                        &*self.dialect,
                        &self.simd,
                        &mut eval_arena,
                        false,
                    )?);
                }
                let rows = chunk_to_rows(chunk);
                let Some(BlockingSinkState::HashBuild(tbl)) = &mut self.active_sink else {
                    return Err(SagaxError::Execution("missing HashBuild state".to_owned()));
                };
                for (pos, row) in rows.into_iter().enumerate() {
                    let phys = chunk.selection.get(pos) as usize;
                    let key: Vec<ScalarValue> = kcols
                        .iter()
                        .map(|kc| unsafe { kc.get_scalar(phys) })
                        .collect();
                    tbl.push_build_row(key, row)?;
                }
                Ok(None)
            }
            PipelineSink::NestJoinChild {
                child_key,
                child_sort,
                ..
            } => {
                let mut eval_arena = ChunkArena::default();
                let kcol = eval_expr_chunk_in_arena(
                    &child_key,
                    chunk,
                    &self.params,
                    &*self.dialect,
                    &self.simd,
                    &mut eval_arena,
                    false,
                )?;
                let mut scols = Vec::with_capacity(child_sort.len());
                for sk in &child_sort {
                    scols.push((
                        eval_expr_chunk_in_arena(
                            &sk.expr,
                            chunk,
                            &self.params,
                            &*self.dialect,
                            &self.simd,
                            &mut eval_arena,
                            false,
                        )?,
                        sk.dir,
                        sk.nulls,
                    ));
                }
                let specs: Vec<(SortDir, NullOrder)> =
                    child_sort.iter().map(|s| (s.dir, s.nulls)).collect();
                let rows = chunk_to_rows(chunk);
                let Some(BlockingSinkState::NestChild(state, _, _)) = &mut self.active_sink else {
                    return Err(SagaxError::Execution("missing NestChild state".to_owned()));
                };
                let mut key_buf = Vec::new();
                for (pos, row) in rows.into_iter().enumerate() {
                    let phys = chunk.selection.get(pos) as usize;
                    let k = unsafe { kcol.get_scalar(phys) };
                    let svals: Vec<ScalarValue> = scols
                        .iter()
                        .map(|(c, _, _)| unsafe { c.get_scalar(phys) })
                        .collect();
                    encode_composite_sort_key(&svals, &specs, &mut key_buf);
                    state.push_child(k, key_buf.clone(), row);
                }
                Ok(None)
            }
            PipelineSink::NestJoinParent {
                nest_id,
                buf_id,
                parent_key,
            } => {
                let mut eval_arena = ChunkArena::default();
                let pcol = eval_expr_chunk_in_arena(
                    &parent_key,
                    chunk,
                    &self.params,
                    &*self.dialect,
                    &self.simd,
                    &mut eval_arena,
                    false,
                )?;
                let rows = chunk_to_rows(chunk);
                let state = self.nest_states[nest_id as usize].as_ref().ok_or_else(|| {
                    SagaxError::Execution("missing NestJoinChild state".to_owned())
                })?;
                for (pos, mut prow) in rows.into_iter().enumerate() {
                    let phys = chunk.selection.get(pos) as usize;
                    let pk = unsafe { pcol.get_scalar(phys) };
                    let children = if pk.is_null() {
                        Vec::new()
                    } else {
                        state
                            .children
                            .get(&HashableKey(vec![pk]))
                            .cloned()
                            .unwrap_or_default()
                    };
                    let list =
                        ScalarValue::List(children.into_iter().map(ScalarValue::List).collect());
                    prow.push(list);
                    self.buffers[buf_id as usize].push(prow);
                }
                Ok(None)
            }
            PipelineSink::Distinct { .. } => {
                let rows = chunk_to_rows(chunk);
                let Some(BlockingSinkState::Distinct(dist)) = &mut self.active_sink else {
                    return Err(SagaxError::Execution("missing Distinct state".to_owned()));
                };
                for row in rows {
                    dist.push(row);
                }
                Ok(None)
            }
            PipelineSink::SetOpSide {
                set_id, is_left, ..
            } => {
                let rows = chunk_to_rows(chunk);
                let Some(st) = &mut self.set_states[set_id as usize] else {
                    return Err(SagaxError::Execution("missing SetOpState".to_owned()));
                };
                for row in rows {
                    st.push(is_left, row);
                }
                Ok(None)
            }
            PipelineSink::RankFusionSide { rf_id, is_left, .. } => {
                let rows = chunk_to_rows(chunk);
                let Some(rf) = &mut self.rf_states[rf_id as usize] else {
                    return Err(SagaxError::Execution("missing RankFusionState".to_owned()));
                };
                for row in rows {
                    rf.push(is_left, row);
                }
                Ok(None)
            }
        }
    }

    pub(super) fn stage_lookup_right_width(&self, stage_idx: usize) -> usize {
        match &self.program.pipelines[self.state.pipeline_idx].stages[stage_idx] {
            StageOp::LookupJoin { right_schema, .. } => right_schema.len(),
            _ => 0,
        }
    }

    pub(super) fn stage_op_index(&self, stage_idx: usize) -> u16 {
        match &self.program.pipelines[self.state.pipeline_idx].stages[stage_idx] {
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

pub(super) fn fill_meta_cols(
    chunk: &mut DataChunk,
    base_col: usize,
    entries: &[sagax_data::RowEntry<'_>],
) -> Result<()> {
    let mut arena = ChunkArena::default();
    for entry in entries {
        let doc_id = entry.doc_id.unwrap_or(&[]).to_vec();
        chunk.columns[base_col].push_scalar(&ScalarValue::Bytes(doc_id), &mut arena)?;
        chunk.columns[base_col + 1].push_scalar(&ScalarValue::Bool(entry.deleted), &mut arena)?;
        chunk.columns[base_col + 2]
            .push_scalar(&ScalarValue::Int64(entry.version as i64), &mut arena)?;
    }
    // Intern long doc_id views into `chunk.arena`.
    chunk.columns[base_col].clear();
    for entry in entries {
        let doc_id = entry.doc_id.unwrap_or(&[]);
        chunk.columns[base_col]
            .push_scalar(&ScalarValue::Bytes(doc_id.to_vec()), &mut chunk.arena)?;
    }
    Ok(())
}

pub(super) fn rows_to_chunk(rows: &[Vec<ScalarValue>], schema: &[DataType]) -> Result<DataChunk> {
    let mut chunk = DataChunk::with_schema(schema, rows.len().max(1));
    for row in rows {
        for (col, val) in chunk.columns.iter_mut().zip(row.iter()) {
            col.push_scalar(val, &mut chunk.arena)?;
        }
    }
    chunk.row_count = rows.len();
    chunk.selection = SelectionVector::new_flat(rows.len());
    Ok(chunk)
}

pub(super) fn chunk_to_rows(chunk: &DataChunk) -> Vec<Vec<ScalarValue>> {
    let mut rows = Vec::with_capacity(chunk.selection.len());
    for pos in 0..chunk.selection.len() {
        let phys = chunk.selection.get(pos) as usize;
        let row: Vec<ScalarValue> = chunk
            .columns
            .iter()
            .map(|c| unsafe { c.get_scalar(phys) })
            .collect();
        rows.push(row);
    }
    rows
}

fn collect_leaves(j: &sagax_core::JsonValue, out: &mut Vec<sagax_core::JsonValue>) {
    use sagax_core::JsonValue;
    match j {
        JsonValue::Array(items) => {
            for item in items {
                collect_leaves(item, out);
            }
        }
        JsonValue::Object(entries) => {
            for (_, v) in entries {
                collect_leaves(v, out);
            }
        }
        leaf => out.push(leaf.clone()),
    }
}
