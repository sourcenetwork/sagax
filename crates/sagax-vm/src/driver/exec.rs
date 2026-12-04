//! Pipeline sink initialization, boundary finalization, and Grace-hash outer/spilled draining.

use std::sync::Arc;

use sagax_core::{NullOrder, ParamValue, Result, SagaxError, ScalarValue, SortDir};
use sagax_plan::JoinKind;

use super::agg_sink::{GroupSink, roomy_ledger};
use super::pools::Slot;
use super::sinks::eval_hash_join_over_table;
use super::{BlockingSinkState, DriverCore, PipeStageWait, RowSink, SpilledPartition, Step};
use crate::blocking::{
    BoundedTopK, DistinctState, ExternalHashGroupBy, ExternalSort, HashJoinTable, NestJoinState,
};
use crate::bytecode::{BytecodeProgram, PipelineSink, PipelineSource, StageOp};

impl DriverCore<'_> {
    pub(super) fn advance_pipeline(&mut self) {
        let finished = self.scratch.state.pipeline_idx;
        self.scratch.pools.chunk(finished, Slot::Pack).reset();
        self.scratch.state.pipeline_idx += 1;
        self.source_eof = false;
        self.page_cursor = 0;
        self.scan_rows_seen = 0;
        self.pending_chunks.clear();
        self.limit_seen = 0;
        self.limit_emitted = 0;
        self.spilled_join_part = 0;
        self.scratch.spilled_join_open = None;
        self.spilled_join_nulls_done = false;
        self.right_outer_drained = false;
        self.scratch.pack_active = false;
        self.scratch.pack_input_views = false;
        self.scratch.scan_range_built = false;
        self.scratch.wait = PipeStageWait::Idle;
    }

    pub(super) fn ensure_sink_initialized(&mut self, prog: &BytecodeProgram) -> Result<()> {
        if self.scratch.active_sink.is_some() {
            return Ok(());
        }
        let sink = prog.pipelines[self.scratch.state.pipeline_idx].sink.clone();
        let params = self.params;
        self.scratch.active_sink = match sink {
            PipelineSink::Sort {
                keys,
                prefix_sorted_len,
                ..
            } => {
                let specs: Vec<(SortDir, NullOrder)> =
                    keys.iter().map(|k| (k.dir, k.nulls)).collect();
                let sorter = ExternalSort::new(
                    self.ledger.clone(),
                    self.spill.clone(),
                    self.soft_spill_budget,
                )
                .with_prefix_sorted_len(prefix_sorted_len);
                Some(BlockingSinkState::Sort(sorter, specs, prefix_sorted_len))
            }
            PipelineSink::TopK {
                keys,
                limit_param,
                offset_param,
                ..
            } => {
                let limit = match params[limit_param as usize] {
                    ParamValue::Int64(v) => usize::try_from(v).ok(),
                    _ => return Err(SagaxError::Execution("TopK limit must be Int64".to_owned())),
                };
                let offset = match params[offset_param as usize] {
                    ParamValue::Int64(v) => usize::try_from(v.max(0)).unwrap_or(usize::MAX),
                    _ => {
                        return Err(SagaxError::Execution(
                            "TopK offset must be Int64".to_owned(),
                        ));
                    }
                };
                let specs: Vec<(SortDir, NullOrder)> =
                    keys.iter().map(|k| (k.dir, k.nulls)).collect();
                match limit {
                    Some(limit) => Some(BlockingSinkState::TopK(
                        BoundedTopK::new_with_ledger(limit, offset, self.ledger.clone()),
                        specs,
                    )),
                    // A negative limit means no limit: sort with spill, as the reference does.
                    None => Some(BlockingSinkState::TopKUnlimited(
                        ExternalSort::new(
                            self.ledger.clone(),
                            self.spill.clone(),
                            self.soft_spill_budget,
                        ),
                        specs,
                        offset,
                        0,
                    )),
                }
            }
            PipelineSink::Aggregate {
                group_by,
                aggs,
                keep_group_members,
                ..
            } if !keep_group_members && roomy_ledger(&*self.ledger) => {
                let pipe_idx = self.scratch.state.pipeline_idx;
                let input = self
                    .scratch
                    .stage_schema
                    .get(pipe_idx)
                    .and_then(|s| s.get(prog.pipelines[pipe_idx].stages.len()))
                    .ok_or_else(|| {
                        SagaxError::Execution("the aggregate has no input schema".to_owned())
                    })?;
                Some(BlockingSinkState::Group(Box::new(GroupSink::new(
                    &group_by,
                    &aggs,
                    input,
                    self.soft_spill_budget,
                    &*self.dialect,
                    &mut self.scratch.group_mem,
                )?)))
            }
            PipelineSink::Aggregate {
                aggs,
                group_by,
                keep_group_members,
                ..
            } => {
                let kinds = aggs.iter().map(|a| a.kind).collect();
                Some(BlockingSinkState::Aggregate(ExternalHashGroupBy::new(
                    kinds,
                    keep_group_members,
                    group_by.is_empty(),
                    self.ledger.clone(),
                    self.spill.clone(),
                    self.soft_spill_budget,
                )))
            }
            PipelineSink::HashJoinBuild { .. } => {
                let width = prog.pipelines[self.scratch.state.pipeline_idx]
                    .output_schema
                    .len();
                Some(BlockingSinkState::HashBuild(HashJoinTable::new_with_spill(
                    self.ledger.clone(),
                    self.spill.clone(),
                    self.soft_spill_budget,
                    width,
                )))
            }
            PipelineSink::NestJoinChild {
                child_sort,
                child_limit_param,
                child_offset_param,
                ..
            } => {
                let limit = child_limit_param
                    .map(|p| match params[p as usize] {
                        ParamValue::Int64(v) if v >= 0 => Ok(v as usize),
                        _ => Err(SagaxError::Execution(
                            "NestJoin child limit must be non-negative Int64".to_owned(),
                        )),
                    })
                    .transpose()?;
                let offset = child_offset_param
                    .map(|p| match params[p as usize] {
                        ParamValue::Int64(v) if v >= 0 => Ok(v as usize),
                        _ => Err(SagaxError::Execution(
                            "NestJoin child offset must be non-negative Int64".to_owned(),
                        )),
                    })
                    .transpose()?
                    .unwrap_or(0);
                Some(BlockingSinkState::NestChild(
                    NestJoinState::new_with_ledger(self.ledger.clone()),
                    !child_sort.is_empty(),
                    limit,
                    offset,
                ))
            }
            PipelineSink::Distinct { key_cols, .. } => Some(BlockingSinkState::Distinct(
                DistinctState::new_with_ledger(key_cols, self.ledger.clone()),
            )),
            PipelineSink::Emit { .. }
            | PipelineSink::NestJoinParent { .. }
            | PipelineSink::SetOpSide { .. }
            | PipelineSink::RankFusionSide { .. } => None,
        };
        Ok(())
    }

    pub(super) fn finish_current_pipeline(
        &mut self,
        prog: &BytecodeProgram,
        budget_left: &mut usize,
        sink: &mut dyn RowSink,
    ) -> Result<Option<Step>> {
        // 1. Flush any sparse packed batch buffered before a blocking sink.
        self.flush_packed_blocking_chunk(prog)?;

        // 2. Drain any spilled Grace-hash join partitions or Right/Full unmatched right rows.
        if let Some(step) = self.drain_pending_hash_join_eof(prog, budget_left, sink)? {
            return Ok(Some(step));
        }

        // 3. Finalize blocking sink state (Sort/Aggregate use incremental cursors yielding on budget).
        let sink_desc = prog.pipelines[self.scratch.state.pipeline_idx].sink.clone();
        let active = self.scratch.active_sink.take();
        match (sink_desc, active) {
            (PipelineSink::Sort { buf_id, .. }, Some(BlockingSinkState::Sort(sorter, _, _))) => {
                let cursor = sorter.into_cursor()?;
                self.scratch.wait = PipeStageWait::FinalizingSort { buf_id, cursor };
                return Ok(None);
            }
            (PipelineSink::Aggregate { buf_id, .. }, Some(BlockingSinkState::Aggregate(agg))) => {
                let cursor = agg.into_cursor()?;
                self.scratch.wait = PipeStageWait::FinalizingAggregate { buf_id, cursor };
                return Ok(None);
            }
            (PipelineSink::Aggregate { buf_id, .. }, Some(BlockingSinkState::Group(sink))) => {
                self.scratch.wait = PipeStageWait::FinalizingGroup { buf_id, sink };
                return Ok(None);
            }
            (
                PipelineSink::TopK { buf_id, .. },
                Some(BlockingSinkState::TopKUnlimited(sorter, _, offset, _)),
            ) => {
                let cursor = sorter.into_cursor()?.with_skip(offset);
                self.scratch.wait = PipeStageWait::FinalizingSort { buf_id, cursor };
                return Ok(None);
            }
            (PipelineSink::TopK { buf_id, .. }, Some(BlockingSinkState::TopK(topk, _))) => {
                self.scratch
                    .state
                    .record_peak_memory(topk.peak_held_bytes() as u64);
                self.scratch.buffers[buf_id as usize] = topk.finish();
            }
            (
                PipelineSink::HashJoinBuild { table_id, .. },
                Some(BlockingSinkState::HashBuild(mut tbl)),
            ) => {
                tbl.seal()?;
                self.scratch.state.record_spill(tbl.spill_bytes());
                self.scratch
                    .state
                    .record_peak_memory(tbl.peak_held_bytes() as u64);
                self.join_tables[table_id as usize] = Some(tbl);
            }
            (
                PipelineSink::NestJoinChild { nest_id, .. },
                Some(BlockingSinkState::NestChild(mut state, has_sort, limit, offset)),
            ) => {
                state.seal(has_sort, limit, offset);
                self.scratch
                    .state
                    .record_peak_memory(state.peak_held_bytes() as u64);
                self.nest_states[nest_id as usize] = Some(state);
            }
            (PipelineSink::Distinct { buf_id, .. }, Some(BlockingSinkState::Distinct(dist))) => {
                self.scratch
                    .state
                    .record_peak_memory(dist.peak_held_bytes() as u64);
                self.scratch.buffers[buf_id as usize] = dist.finish();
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
                    self.scratch
                        .state
                        .record_peak_memory(st.peak_held_bytes() as u64);
                    self.scratch.buffers[buf_id as usize] = st.finish(kind);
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
                    ParamValue::Int64(v) => v,
                    _ => 60,
                };
                if let Some(rf) = self.rf_states[rf_id as usize].take() {
                    self.scratch
                        .state
                        .record_peak_memory(rf.peak_held_bytes() as u64);
                    self.scratch.buffers[buf_id as usize] = rf.finish(id_col, score_col, k);
                }
            }
            _ => {}
        }
        self.advance_pipeline();
        Ok(None)
    }

    fn drain_pending_hash_join_eof(
        &mut self,
        prog: &BytecodeProgram,
        budget_left: &mut usize,
        sink: &mut dyn RowSink,
    ) -> Result<Option<Step>> {
        if self.join_tables.is_empty() {
            return Ok(None);
        }
        let pipe_idx = self.scratch.state.pipeline_idx;
        let pipe = &prog.pipelines[pipe_idx];
        if !pipe
            .stages
            .iter()
            .any(|s| matches!(s, StageOp::HashJoinProbe { .. }))
        {
            return Ok(None);
        }
        let mut found = None;
        for (stage_idx, stage) in pipe.stages.iter().enumerate() {
            if let StageOp::HashJoinProbe {
                op_index,
                table_id,
                on_filter,
                right_schema,
                kind,
                ..
            } = stage
            {
                // The pooled input schema of the probe: the probe's left side.
                let left_schema = Arc::clone(&self.scratch.stage_schema[pipe_idx][stage_idx]);
                found = Some((
                    stage_idx,
                    *op_index,
                    *table_id,
                    on_filter.clone(),
                    right_schema.clone(),
                    *kind,
                    left_schema,
                ));
                break;
            }
        }
        let Some((stage_idx, op_index, table_id, on_filter, right_schema, kind, left_schema)) =
            found
        else {
            return Ok(None);
        };
        let left_width = left_schema.len();

        let is_spilled = self.join_tables[table_id as usize]
            .as_ref()
            .is_some_and(HashJoinTable::is_spilled);
        if is_spilled {
            let cap = self.scratch.state.knobs.chunk_cap.max(1);
            loop {
                let Some(open) = self.scratch.spilled_join_open.as_mut() else {
                    if self.spilled_join_part >= 16 {
                        break;
                    }
                    if *budget_left == 0 {
                        self.scratch.wait = PipeStageWait::FinishingPipeline;
                        return Ok(Some(Step::Yield));
                    }
                    let p = self.spilled_join_part;
                    self.spilled_join_part += 1;
                    let tbl = self.join_tables[table_id as usize]
                        .as_mut()
                        .ok_or_else(|| {
                            SagaxError::Execution("missing HashJoin build table".to_owned())
                        })?;
                    self.scratch.spilled_join_open =
                        tbl.take_spilled_partition(p)?
                            .map(|(table, probe)| SpilledPartition {
                                table,
                                probe,
                                probed: 0,
                            });
                    continue;
                };
                if *budget_left == 0 {
                    self.scratch.wait = PipeStageWait::FinishingPipeline;
                    return Ok(Some(Step::Yield));
                }
                // One chunk of probe rows read back and charged once.
                let n = cap.min(open.probe.len() - open.probed);
                let mut join_arena = self.scratch.mem.lend_arena()?;
                let joined = eval_hash_join_over_table(
                    &mut open.table,
                    &open.probe[open.probed..open.probed + n],
                    on_filter.as_ref(),
                    kind,
                    &left_schema,
                    &right_schema,
                    self.scratch.param_cache.args(self.params),
                    &*self.dialect,
                    &self.scratch.simd,
                    &mut self.scratch.param_tables,
                    &mut self.scratch.join,
                    &mut join_arena,
                    &mut self.scratch.join_on_chunk,
                );
                self.scratch.mem.reclaim_arena(join_arena)?;
                let (hits, misses) = joined?;
                let mut out_rows = core::mem::take(&mut self.scratch.join.out_rows);
                open.probed += n;
                *budget_left = budget_left.saturating_sub(n);
                let unmatched = if open.probed >= open.probe.len() {
                    let done = self.scratch.spilled_join_open.take();
                    match done {
                        Some(d) if matches!(kind, JoinKind::Right | JoinKind::Full) => {
                            d.table.unmatched_right_rows(left_width)
                        }
                        _ => Vec::new(),
                    }
                } else {
                    Vec::new()
                };
                self.scratch.state.record_probe(op_index, hits, misses);
                self.scratch.state.record_op(op_index, n, out_rows.len());
                self.scratch.state.record_op(op_index, 0, unmatched.len());
                let stopped = if out_rows.is_empty() {
                    None
                } else {
                    self.continue_stages_from(prog, stage_idx + 1, &out_rows, sink)?
                };
                out_rows.clear();
                self.scratch.join.out_rows = out_rows;
                if let Some(step) = stopped {
                    if !unmatched.is_empty() {
                        self.pending_chunks
                            .push_back((unmatched.into_iter(), stage_idx + 1));
                    }
                    return Ok(Some(step));
                }
                if let Some(step) =
                    self.drain_rows_chunked(prog, stage_idx + 1, unmatched, budget_left, sink)?
                {
                    return Ok(Some(step));
                }
            }
            if !self.spilled_join_nulls_done {
                self.spilled_join_nulls_done = true;
                let (null_probe, null_right, spill_b) = {
                    let tbl = self.join_tables[table_id as usize]
                        .as_mut()
                        .ok_or_else(|| {
                            SagaxError::Execution("missing HashJoin build table".to_owned())
                        })?;
                    let np = tbl.take_spilled_null_probe()?;
                    let nr = tbl.take_spilled_null_right()?;
                    let sb = tbl.spill_bytes();
                    (np, nr, sb)
                };
                self.scratch.state.record_spill(spill_b);
                let mut extra = Vec::new();
                if matches!(kind, JoinKind::Left | JoinKind::Full | JoinKind::Anti) {
                    for mut lr in null_probe {
                        if matches!(kind, JoinKind::Left | JoinKind::Full) {
                            lr.resize(left_width + right_schema.len(), ScalarValue::Null);
                        }
                        extra.push(lr);
                    }
                }
                if matches!(kind, JoinKind::Right | JoinKind::Full) {
                    for rr in null_right {
                        let mut combined = vec![ScalarValue::Null; left_width];
                        combined.extend(rr);
                        extra.push(combined);
                    }
                }
                return self.drain_rows_chunked(prog, stage_idx + 1, extra, budget_left, sink);
            }
            return Ok(None);
        }

        if matches!(kind, JoinKind::Right | JoinKind::Full) && !self.right_outer_drained {
            self.right_outer_drained = true;
            let unmatched = self.join_tables[table_id as usize]
                .as_ref()
                .map_or_else(Vec::new, |t| t.unmatched_right_rows(left_width));
            self.scratch.state.record_op(op_index, 0, unmatched.len());
            return self.drain_rows_chunked(prog, stage_idx + 1, unmatched, budget_left, sink);
        }
        Ok(None)
    }

    /// Admit `rows` through the stages from `stage` a chunk at a time, charging each chunk. Rows
    /// the budget leaves behind stay pending and the pipeline resumes finishing after them.
    fn drain_rows_chunked(
        &mut self,
        prog: &BytecodeProgram,
        stage: usize,
        rows: Vec<Vec<ScalarValue>>,
        budget_left: &mut usize,
        sink: &mut dyn RowSink,
    ) -> Result<Option<Step>> {
        if rows.is_empty() {
            return Ok(None);
        }
        self.pending_chunks.push_back((rows.into_iter(), stage));
        if let Some(step) = self.drain_pending_chunks(prog, budget_left, sink)? {
            return Ok(Some(step));
        }
        if self.pending_chunks.is_empty() {
            return Ok(None);
        }
        self.scratch.wait = PipeStageWait::FinishingPipeline;
        Ok(Some(Step::Yield))
    }

    pub(super) fn scan_stop_bound(&self, prog: &BytecodeProgram) -> Option<usize> {
        let pipe = &prog.pipelines[self.scratch.state.pipeline_idx];
        let PipelineSource::Scan {
            limit_param: Some(lp),
            ..
        } = pipe.source
        else {
            return None;
        };
        let limit = match self.params.get(lp as usize) {
            Some(ParamValue::Int64(v)) if *v >= 0 => *v as usize,
            _ => return None,
        };
        let offset = match pipe.stages.first() {
            Some(StageOp::Limit { offset_param, .. }) => {
                match self.params.get(*offset_param as usize) {
                    Some(ParamValue::Int64(v)) if *v > 0 => *v as usize,
                    _ => 0,
                }
            }
            _ => 0,
        };
        Some(limit.saturating_add(offset))
    }
}
