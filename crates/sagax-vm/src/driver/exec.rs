//! Pipeline sink initialization and boundary finalization.

use sagax_core::{NullOrder, ParamValue, Result, SagaxError, SortDir};

use super::agg_sink::{GroupSink, roomy_ledger};
use super::pools::Slot;
use super::{BlockingSinkState, DriverCore, PipeStageWait, RowSink, Step};
use crate::blocking::{
    BoundedTopK, DistinctState, ExternalHashGroupBy, ExternalSort, NestJoinState,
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
        self.scratch.join.reset_end();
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
            sink @ PipelineSink::HashJoinBuild { .. } => Some(self.new_join_table(prog, &sink)?),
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

        // 2. Finish the join probes of the pipeline: spilled passes and unmatched build rows.
        if let Some(step) = self.finish_joins(prog, budget_left, sink)? {
            return Ok(Some(step));
        }

        // 2b. Flush any sparse packed batch buffered by join-end rows before finalizing the sink.
        self.flush_packed_blocking_chunk(prog)?;
        debug_assert!(!self.scratch.pack_active);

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
                // A table that spilled ends its build with `finish_build`, in one call; one that
                // did not seals in steps the budget bounds, and the next call comes back here.
                if tbl.is_spilled() {
                    tbl.finish_build(&mut self.scratch.mem, &*self.spill)?;
                } else if !tbl.seal(&mut self.scratch.mem, budget_left)? {
                    self.scratch.active_sink = Some(BlockingSinkState::HashBuild(tbl));
                    self.scratch.wait = PipeStageWait::FinishingPipeline;
                    return Ok(Some(Step::Yield));
                }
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
