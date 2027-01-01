//! Pipeline sink initialization and boundary finalization.

use std::sync::Arc;

use sagax_core::{IndexId, NullOrder, ParamValue, Result, SagaxError, ScanRange, SortDir};

use super::agg_sink::{GroupSink, roomy_ledger};
use super::pools::Slot;
use super::sinks;
use super::{BlockingSinkState, DriverCore, PipeStageWait, RowSink, Step};
use crate::blocking::{
    BoundedTopK, DistinctState, ExternalHashGroupBy, ExternalSort, NestJoinState,
};
use crate::bytecode::{BytecodeProgram, PipelineSink, PipelineSource, StageOp};

impl DriverCore<'_> {
    /// Admit the pending rows a chunk at a time while budget is left, charging each chunk once.
    /// Returns the step when the sink stops inside a chunk.
    pub(super) fn drain_pending_chunks(
        &mut self,
        prog: &BytecodeProgram,
        budget_left: &mut usize,
        sink: &mut dyn RowSink,
    ) -> Result<Option<Step>> {
        let cap = self.chunk_cap();
        while *budget_left > 0
            && let Some((rows, start_stage)) = self.pending_chunks.front_mut()
        {
            let start_stage = *start_stage;
            let n = cap.min(rows.len());
            let taken = rows.as_slice();
            // The chunk is filled from the front of the remaining rows, which are then dropped.
            let filled = sinks::fill_chunk_from_rows(
                self.scratch
                    .pools
                    .chunk(self.scratch.state.pipeline_idx, Slot::Source),
                &taken[..n],
                &self.scratch.stage_schema[self.scratch.state.pipeline_idx][start_stage],
            );
            rows.by_ref().take(n).for_each(drop);
            if rows.len() == 0 {
                self.pending_chunks.pop_front();
            }
            filled?;
            *budget_left = budget_left.saturating_sub(n);
            if let Some(step) =
                self.run_chunk_through_stages(prog, Slot::Source, start_stage, false, None, sink)?
            {
                return Ok(Some(step));
            }
            if self.stage_stopped_by_limit(start_stage) {
                break;
            }
        }
        Ok(None)
    }

    /// Whether a filled `Limit` stage has stopped new source admission for the current pipeline.
    #[inline]
    pub(super) fn source_stopped_by_limit(&self) -> bool {
        self.limit_stopped_at.is_some()
    }

    /// Whether stage `stage_idx` sits below a filled `Limit` stage and should stop producing rows.
    /// Stages at or above a filled `Limit` (for example a `HashJoinProbe` above a `Limit`) are
    /// never stopped by it.
    #[inline]
    pub(super) fn stage_stopped_by_limit(&self, stage_idx: usize) -> bool {
        self.limit_stopped_at.is_some_and(|lim| stage_idx < lim)
    }

    pub(super) fn advance_pipeline(&mut self) {
        let finished = self.scratch.state.pipeline_idx;
        self.scratch.pools.chunk(finished, Slot::Pack).reset();
        self.scratch.state.pipeline_idx += 1;
        self.source_eof = false;
        self.page_cursor = 0;
        self.scan_rows_seen = 0;
        self.pending_chunks.clear();
        self.scratch.limit_counts.clear();
        self.limit_stopped_at = None;
        self.pipeline_checked = false;
        self.scratch.join.reset_end();
        self.scratch.pack_active = false;
        self.scratch.pack_input_views = false;
        self.scratch.scan_range_built = false;
        self.scratch.wait = PipeStageWait::Idle;
    }

    /// Stage index of the highest `LIMIT 0` stage reachable in `pipe` without crossing a
    /// `HostStep` or any fallible expression, so the pipeline can short-circuit its source (and
    /// any stages below that limit) before scanning while preserving blocking sinks and any
    /// `Right`/`Full` join above the limit.
    pub(super) fn pipeline_upfront_zero_limit_stage(
        &self,
        pipe: &crate::bytecode::PipelineCode,
    ) -> Option<usize> {
        let mut zero_stage = None;
        for (idx, stage) in pipe.stages.iter().enumerate() {
            match stage {
                StageOp::Limit { limit_param, .. } => {
                    if matches!(self.params[*limit_param as usize], ParamValue::Int64(0)) {
                        zero_stage = Some(idx);
                    }
                }
                StageOp::HostStep { .. } => break,
                StageOp::Filter { predicates, .. } if predicates.iter().any(|p| p.fallible) => {
                    break;
                }
                StageOp::Project { exprs, .. } if exprs.iter().any(|e| e.fallible) => {
                    break;
                }
                StageOp::HashJoinProbe {
                    left_keys,
                    on_filter,
                    ..
                } if left_keys.iter().any(|k| k.fallible)
                    || on_filter.as_ref().is_some_and(|f| f.fallible) =>
                {
                    break;
                }
                StageOp::Filter { .. }
                | StageOp::Project { .. }
                | StageOp::LookupJoin { .. }
                | StageOp::HashJoinProbe { .. }
                | StageOp::Unnest { .. }
                | StageOp::AccessGate { .. } => {}
            }
        }
        zero_stage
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

        // `finish_joins` flushes the pack in `EndPhase::Done` before it releases each join table,
        // so no pack is active here.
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

    /// The range of this pipeline's scan, built at its first page request and shared by
    /// `Arc::clone` afterwards. Refills in place when the host dropped its old request.
    pub(super) fn page_range(
        &mut self,
        index: Option<IndexId>,
        bound_params: Option<(u16, u16)>,
        reverse: bool,
    ) -> Result<Arc<ScanRange>> {
        if !self.scratch.scan_range_built {
            let params = self.params;
            let key_bounds = self.key_bounds.as_deref();
            let build = |out: &mut ScanRange| -> Result<()> {
                out.reverse = reverse;
                let (Some(index), Some((lo_p, hi_p))) = (index, bound_params) else {
                    out.lower = sagax_core::ScanBound::Unbounded;
                    out.upper = sagax_core::ScanBound::Unbounded;
                    return Ok(());
                };
                let lo_val = params[lo_p as usize];
                let hi_val = params[hi_p as usize];
                if let Some(kb) = key_bounds {
                    let lo_param = (!matches!(lo_val, ParamValue::Null)).then_some([lo_val]);
                    let hi_param = (!matches!(hi_val, ParamValue::Null)).then_some([hi_val]);
                    return kb.build_composite_bounds_into(
                        index,
                        lo_param.as_ref().map(|a| a.as_slice()),
                        true,
                        hi_param.as_ref().map(|a| a.as_slice()),
                        true,
                        reverse,
                        out,
                    );
                }
                refill_included(&mut out.lower, lo_val);
                refill_included(&mut out.upper, hi_val);
                Ok(())
            };
            match Arc::get_mut(&mut self.scratch.scan_range) {
                Some(out) => build(out)?,
                None => {
                    let mut fresh = ScanRange::default();
                    build(&mut fresh)?;
                    self.scratch.scan_range = Arc::new(fresh);
                }
            }
            self.scratch.scan_range_built = true;
        }
        Ok(Arc::clone(&self.scratch.scan_range))
    }
}

/// Sets `bound` to the raw bytes of `value`, reusing the buffer it already holds.
fn refill_included(bound: &mut sagax_core::ScanBound, value: ParamValue<'_>) {
    use sagax_core::ScanBound;
    let ParamValue::Bytes(b) = value else {
        *bound = ScanBound::Unbounded;
        return;
    };
    let mut buf = match core::mem::replace(bound, ScanBound::Unbounded) {
        ScanBound::Included(v) | ScanBound::Excluded(v) => v,
        ScanBound::Unbounded => Vec::new(),
    };
    buf.clear();
    buf.extend_from_slice(b);
    *bound = ScanBound::Included(buf);
}

impl core::fmt::Debug for PipeStageWait<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Idle => f.write_str("Idle"),
            Self::WaitingPage => f.write_str("WaitingPage"),
            Self::WaitingIndexDocs { .. } => f.write_str("WaitingIndexDocs"),
            Self::WaitingKeysLookup { .. } => f.write_str("WaitingKeysLookup"),
            Self::Failed(err) => f.debug_tuple("Failed").field(err).finish(),
            Self::WaitingHostStep { op_index, .. } => f
                .debug_struct("WaitingHostStep")
                .field("op_index", op_index)
                .finish(),
            Self::WaitingAccessMask { op_index, .. } => f
                .debug_struct("WaitingAccessMask")
                .field("op_index", op_index)
                .finish(),
            Self::DrainingEmit { offset, .. } => f
                .debug_struct("DrainingEmit")
                .field("offset", offset)
                .finish(),
            Self::DrainingBufferEmit { buf_id, offset, .. } => f
                .debug_struct("DrainingBufferEmit")
                .field("buf_id", buf_id)
                .field("offset", offset)
                .finish(),
            _ => f.write_str("PipeStageWait"),
        }
    }
}

impl core::fmt::Debug for BlockingSinkState<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("BlockingSinkState")
    }
}
