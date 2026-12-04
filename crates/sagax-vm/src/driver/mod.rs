//! Resumable bounded-budget pipeline driver with zero-alloc [`DriverScratch`] reuse.

mod decode;
mod exec;
mod place;
mod pools;
use pools::Slot;
mod scratch;
mod single_row;
mod sinks;
mod stages;
mod types;

use std::collections::VecDeque;
use std::sync::Arc;

use rapidhash::RapidHashMap;
use sagax_core::{
    DataType, Dialect, IndexId, KeyBounds, Ledger, NullOrder, ParamValue, Result, RunStats,
    SagaxError, ScalarValue, ScanRange, SortDir, SpillStore,
};
use sagax_data::{FallbackDecoder, LayoutRegistry};
use sagax_plan::{JoinKind, SinkMode};
use sagax_simd::SimdTable;

pub use scratch::DriverScratch;
pub use single_row::eval_single_row_filter;
use types::emit_one_slice;
pub use types::{
    DocIdSink, HostStepRequest, KeySink, KeysRequest, MemoryRowSink, PageRequest, ResumeInput,
    RowSink, SinkStatus, Step,
};

use crate::blocking::{
    BoundedTopK, DistinctState, ExternalHashGroupBy, ExternalSort, GroupFinalizeCursor,
    HashJoinTable, HashableKey, NestJoinState, RankFusionState, SetOpState, SortMergeCursor,
};
use crate::bytecode::{BytecodeProgram, PipelineSink, PipelineSource};
use crate::state::{ExecutionKnobs, NativeHooks};

pub(super) enum PipeStageWait {
    Idle,
    WaitingPage {
        cursor: u64,
    },
    WaitingIndexDocs {
        schema: Vec<DataType>,
        requested_keys: Vec<ScalarValue>,
    },
    WaitingKeysLookup {
        left_rows: Vec<Vec<ScalarValue>>,
        left_key_col: u16,
        kind: JoinKind,
        stage_idx: usize,
    },
    WaitingHostStep {
        op_index: u16,
        base_rows: Vec<Vec<ScalarValue>>,
        stage_idx: usize,
    },
    DrainingEmit {
        pending_rows: Vec<Vec<ScalarValue>>,
        offset: usize,
        mode: SinkMode,
        is_nested: bool,
    },
    DrainingBufferEmit {
        buf_id: u16,
        offset: usize,
        mode: SinkMode,
        is_nested: bool,
    },
    FinalizingSort {
        buf_id: u16,
        cursor: SortMergeCursor,
    },
    FinalizingAggregate {
        buf_id: u16,
        cursor: GroupFinalizeCursor,
    },
}

pub(super) enum BlockingSinkState {
    Sort(ExternalSort, Vec<(SortDir, NullOrder)>, u16),
    TopK(BoundedTopK, Vec<(SortDir, NullOrder)>),
    /// A `TopK` without a limit: a spilling sort, `offset` rows dropped at the merge, and a
    /// running arrival number appended to the tie key so equal keys keep input order.
    TopKUnlimited(ExternalSort, Vec<(SortDir, NullOrder)>, usize, u64),
    Aggregate(ExternalHashGroupBy),
    HashBuild(HashJoinTable),
    NestChild(NestJoinState, bool, Option<usize>, usize),
    Distinct(DistinctState),
}

/// Resumable pipeline state machine executing a [`BytecodeProgram`] over pages and budgets.
///
/// The program `Arc` stays here and the execution state lives in `DriverCore`, whose methods
/// take the program by reference: no worker writes the shared reference count per chunk.
pub struct PipelineDriver {
    program: Arc<BytecodeProgram>,
    core: DriverCore,
}

/// Mutable execution state of a [`PipelineDriver`], separate from its program so methods can
/// borrow both at once.
pub(super) struct DriverCore {
    pub(super) dialect: Arc<dyn Dialect>,
    pub(super) layouts: Arc<LayoutRegistry>,
    pub(super) fallback: Option<Arc<dyn FallbackDecoder>>,
    pub(super) key_bounds: Option<Arc<dyn KeyBounds>>,
    pub(super) ledger: Arc<dyn Ledger>,
    pub(super) spill: Arc<dyn SpillStore>,
    pub(super) simd: SimdTable,
    pub(super) scratch: DriverScratch,
    pub(super) join_tables: Vec<Option<HashJoinTable>>,
    pub(super) nest_states: Vec<Option<NestJoinState>>,
    pub(super) set_states: Vec<Option<SetOpState>>,
    pub(super) rf_states: Vec<Option<RankFusionState>>,
    pub(super) active_sink: Option<BlockingSinkState>,
    pub(super) wait: PipeStageWait,
    pub(super) source_eof: bool,
    pub(super) page_cursor: u64,
    pub(super) scan_rows_seen: usize,
    pub(super) pending_chunks: VecDeque<(Vec<Vec<ScalarValue>>, usize)>,
    pub(super) limit_seen: usize,
    pub(super) limit_emitted: usize,
    pub(super) soft_spill_budget: usize,
    pub(super) spilled_join_part: usize,
    pub(super) spilled_join_nulls_done: bool,
    pub(super) right_outer_drained: bool,
}

impl PipelineDriver {
    /// Construct a new driver for `program`, validating and borrowing `params` once at `start`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        program: Arc<BytecodeProgram>,
        params: &[ParamValue<'_>],
        dialect: Arc<dyn Dialect>,
        layouts: Arc<LayoutRegistry>,
        fallback: Option<Arc<dyn FallbackDecoder>>,
        ledger: Arc<dyn Ledger>,
        spill: Arc<dyn SpillStore>,
        simd: SimdTable,
        knobs: ExecutionKnobs,
        native: NativeHooks,
        soft_spill_budget: usize,
    ) -> Result<Self> {
        Self::new_with_scratch(
            program,
            params,
            dialect,
            layouts,
            fallback,
            None,
            ledger,
            spill,
            simd,
            knobs,
            native,
            soft_spill_budget,
            DriverScratch::default(),
        )
    }

    /// Construct a driver reusing worker-owned [`DriverScratch`] and optional [`KeyBounds`].
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_scratch(
        program: Arc<BytecodeProgram>,
        params: &[ParamValue<'_>],
        dialect: Arc<dyn Dialect>,
        layouts: Arc<LayoutRegistry>,
        fallback: Option<Arc<dyn FallbackDecoder>>,
        key_bounds: Option<Arc<dyn KeyBounds>>,
        ledger: Arc<dyn Ledger>,
        spill: Arc<dyn SpillStore>,
        simd: SimdTable,
        knobs: ExecutionKnobs,
        native: NativeHooks,
        soft_spill_budget: usize,
        mut scratch: DriverScratch,
    ) -> Result<Self> {
        scratch.prepare_for_run(&program, params, knobs, native)?;

        let join_tables = (0..program.num_join_tables).map(|_| None).collect();
        let nest_states = (0..program.num_nest_states).map(|_| None).collect();
        let set_states = (0..program.num_set_states)
            .map(|_| Some(SetOpState::new_with_ledger(Arc::clone(&ledger))))
            .collect();
        let rf_states = (0..program.num_rf_states)
            .map(|_| Some(RankFusionState::new_with_ledger(Arc::clone(&ledger))))
            .collect();

        let core = DriverCore {
            dialect,
            layouts,
            fallback,
            key_bounds,
            ledger,
            spill,
            simd,
            scratch,
            join_tables,
            nest_states,
            set_states,
            rf_states,
            active_sink: None,
            wait: PipeStageWait::Idle,
            source_eof: false,
            page_cursor: 0,
            scan_rows_seen: 0,
            pending_chunks: VecDeque::new(),
            limit_seen: 0,
            limit_emitted: 0,
            soft_spill_budget,
            spilled_join_part: 0,
            spilled_join_nulls_done: false,
            right_outer_drained: false,
        };
        Ok(Self { program, core })
    }

    /// Recover the reusable [`DriverScratch`] back into a worker workspace after completion.
    pub fn into_scratch(self) -> DriverScratch {
        self.core.scratch
    }

    /// Swap native kernel hooks at a step boundary (for mid-query tier switching).
    pub fn set_native_hooks(&mut self, hooks: NativeHooks) {
        self.core.scratch.state.set_native_hooks(hooks);
    }

    /// Borrow accumulated execution counters.
    pub fn stats(&self) -> &RunStats {
        &self.core.scratch.state.stats
    }

    /// Number of `IN` and `LIKE` parameter tables built in this run (one per slot expected).
    pub fn param_table_builds(&self) -> u64 {
        self.core.scratch.param_tables.builds()
    }

    /// Borrow accumulated filter stage selectivity observations.
    pub fn last_filter_selectivity(&self) -> &[f64] {
        &self.core.scratch.state.filter_last_selectivity
    }

    /// Run one bounded step of the query, returning the next [`Step`] for the host to fulfil.
    pub fn resume(
        &mut self,
        input: Option<ResumeInput<'_>>,
        budget_rows: usize,
        sink: &mut dyn RowSink,
    ) -> Result<Step> {
        self.core.resume(&self.program, input, budget_rows, sink)
    }
}

impl DriverCore {
    fn resume(
        &mut self,
        prog: &BytecodeProgram,
        mut input: Option<ResumeInput<'_>>,
        budget_rows: usize,
        sink: &mut dyn RowSink,
    ) -> Result<Step> {
        let mut budget_left = budget_rows.max(1);
        loop {
            self.scratch
                .state
                .record_peak_memory(self.ledger.used_bytes() as u64);
            if self.scratch.state.pipeline_idx >= prog.pipelines.len() {
                self.scratch.state.finalize_filter_stats();
                return Ok(Step::Done);
            }

            // 1. Resume any pending drain, blocking finalization, or async continuation first.
            match core::mem::replace(&mut self.wait, PipeStageWait::Idle) {
                PipeStageWait::FinalizingSort { buf_id, mut cursor } => {
                    let take = budget_left.max(64);
                    let done =
                        cursor.next_batch(take, &mut self.scratch.buffers[buf_id as usize])?;
                    self.scratch
                        .state
                        .record_peak_memory(cursor.peak_held_bytes() as u64);
                    if !done {
                        self.wait = PipeStageWait::FinalizingSort { buf_id, cursor };
                        return Ok(Step::Yield);
                    }
                    self.scratch.state.record_spill(cursor.spill_bytes());
                    self.advance_pipeline();
                    continue;
                }
                PipeStageWait::FinalizingAggregate { buf_id, mut cursor } => {
                    let take = budget_left.max(64);
                    let done = cursor.next_batch(
                        take,
                        &*self.dialect,
                        &mut self.scratch.buffers[buf_id as usize],
                    )?;
                    self.scratch
                        .state
                        .record_peak_memory(cursor.peak_held_bytes() as u64);
                    if !done {
                        self.wait = PipeStageWait::FinalizingAggregate { buf_id, cursor };
                        return Ok(Step::Yield);
                    }
                    self.scratch.state.record_spill(cursor.spill_bytes());
                    self.advance_pipeline();
                    continue;
                }
                PipeStageWait::DrainingEmit {
                    pending_rows,
                    mut offset,
                    mode,
                    is_nested,
                } => {
                    while offset < pending_rows.len() {
                        if budget_left == 0 {
                            self.wait = PipeStageWait::DrainingEmit {
                                pending_rows,
                                offset,
                                mode,
                                is_nested,
                            };
                            return Ok(Step::Yield);
                        }
                        let status = emit_one_slice(sink, &pending_rows[offset], mode, is_nested)?;
                        offset += 1;
                        budget_left -= 1;
                        self.scratch.state.stats.total_rows_out += 1;
                        if status == SinkStatus::Full {
                            self.wait = PipeStageWait::DrainingEmit {
                                pending_rows,
                                offset,
                                mode,
                                is_nested,
                            };
                            return Ok(Step::Yield);
                        }
                    }
                    if self.pending_chunks.is_empty() && self.source_eof {
                        if let Some(step) =
                            self.finish_current_pipeline(prog, &mut budget_left, sink)?
                        {
                            return Ok(step);
                        }
                        continue;
                    }
                }
                PipeStageWait::DrainingBufferEmit {
                    buf_id,
                    mut offset,
                    mode,
                    is_nested,
                } => {
                    let buf_len = self.scratch.buffers[buf_id as usize].len();
                    while offset < buf_len {
                        if budget_left == 0 {
                            self.wait = PipeStageWait::DrainingBufferEmit {
                                buf_id,
                                offset,
                                mode,
                                is_nested,
                            };
                            return Ok(Step::Yield);
                        }
                        let row = &self.scratch.buffers[buf_id as usize][offset];
                        let status = emit_one_slice(sink, row, mode, is_nested)?;
                        offset += 1;
                        budget_left -= 1;
                        self.scratch.state.stats.total_rows_out += 1;
                        if status == SinkStatus::Full {
                            self.wait = PipeStageWait::DrainingBufferEmit {
                                buf_id,
                                offset,
                                mode,
                                is_nested,
                            };
                            return Ok(Step::Yield);
                        }
                    }
                    if let Some(step) =
                        self.finish_current_pipeline(prog, &mut budget_left, sink)?
                    {
                        return Ok(step);
                    }
                    continue;
                }
                PipeStageWait::WaitingIndexDocs {
                    schema,
                    requested_keys,
                } => {
                    let Some(ResumeInput::Keys(pairs)) = input.take() else {
                        return Err(SagaxError::Protocol(
                            "expected ResumeInput::Keys for IndexScan fetch_docs".to_owned(),
                        ));
                    };
                    let mut by_key: RapidHashMap<HashableKey, Vec<Vec<ScalarValue>>> =
                        RapidHashMap::default();
                    for (k, r) in pairs {
                        by_key.entry(HashableKey(vec![k])).or_default().push(r);
                    }
                    let mut rows = Vec::with_capacity(requested_keys.len());
                    for k in requested_keys {
                        if let Some(found) = by_key.get(&HashableKey(vec![k])) {
                            rows.extend(found.iter().cloned());
                        }
                    }
                    let pipe_idx = self.scratch.state.pipeline_idx;
                    sinks::fill_chunk_from_rows(
                        self.scratch.pools.chunk(pipe_idx, Slot::Source),
                        &rows,
                        &schema,
                    )?;
                    if let Some(step) = self.run_chunk_through_stages(
                        prog,
                        Slot::Source,
                        0,
                        &mut budget_left,
                        sink,
                    )? {
                        return Ok(step);
                    }
                    if self.source_eof
                        && self.pending_chunks.is_empty()
                        && let Some(step) =
                            self.finish_current_pipeline(prog, &mut budget_left, sink)?
                    {
                        return Ok(step);
                    }
                    continue;
                }
                PipeStageWait::WaitingKeysLookup {
                    left_rows,
                    left_key_col,
                    kind,
                    stage_idx,
                } => {
                    let left_in = left_rows.len();
                    let Some(ResumeInput::Keys(pairs)) = input.take() else {
                        return Err(SagaxError::Protocol(
                            "expected ResumeInput::Keys after NeedKeys".to_owned(),
                        ));
                    };
                    let mut map: RapidHashMap<HashableKey, Vec<Vec<ScalarValue>>> =
                        RapidHashMap::default();
                    for (k, rrow) in pairs {
                        map.entry(HashableKey(vec![k])).or_default().push(rrow);
                    }
                    let mut out_rows = Vec::new();
                    let right_width = self.stage_lookup_right_width(prog, stage_idx);
                    let mut hits = 0usize;
                    let mut misses = 0usize;
                    for lrow in left_rows {
                        let lk = &lrow[left_key_col as usize];
                        let matched = if lk.is_null() {
                            None
                        } else {
                            map.get(&HashableKey(vec![lk.clone()]))
                        };
                        match (kind, matched) {
                            (JoinKind::Inner | JoinKind::Right, Some(rrows)) => {
                                hits += 1;
                                for rr in rrows {
                                    let mut combined = lrow.clone();
                                    combined.extend(rr.iter().cloned());
                                    out_rows.push(combined);
                                }
                            }
                            (JoinKind::Inner | JoinKind::Right, None) => misses += 1,
                            (JoinKind::Left | JoinKind::Full, Some(rrows)) => {
                                hits += 1;
                                for rr in rrows {
                                    let mut combined = lrow.clone();
                                    combined.extend(rr.iter().cloned());
                                    out_rows.push(combined);
                                }
                            }
                            (JoinKind::Left | JoinKind::Full, None) => {
                                misses += 1;
                                let mut combined = lrow;
                                combined.resize(combined.len() + right_width, ScalarValue::Null);
                                out_rows.push(combined);
                            }
                            (JoinKind::Semi, Some(_)) => {
                                hits += 1;
                                out_rows.push(lrow);
                            }
                            (JoinKind::Semi, None) => misses += 1,
                            (JoinKind::Anti, None) => {
                                misses += 1;
                                out_rows.push(lrow);
                            }
                            (JoinKind::Anti, Some(_)) => hits += 1,
                        }
                    }
                    let op_idx = self.stage_op_index(prog, stage_idx);
                    self.scratch.state.record_probe(op_idx, hits, misses);
                    self.scratch
                        .state
                        .record_op(op_idx, left_in, out_rows.len());
                    if let Some(step) = self.continue_stages_from(
                        prog,
                        stage_idx + 1,
                        out_rows,
                        &mut budget_left,
                        sink,
                    )? {
                        return Ok(step);
                    }
                    if self.pending_chunks.is_empty() && self.source_eof {
                        if let Some(step) =
                            self.finish_current_pipeline(prog, &mut budget_left, sink)?
                        {
                            return Ok(step);
                        }
                        continue;
                    }
                }
                PipeStageWait::WaitingHostStep {
                    op_index,
                    base_rows,
                    stage_idx,
                } => {
                    let rows_in = base_rows.len();
                    let Some(ResumeInput::HostColumns(extra)) = input.take() else {
                        return Err(SagaxError::Protocol(
                            "expected ResumeInput::HostColumns after Step::Host".to_owned(),
                        ));
                    };
                    if extra.len() != rows_in {
                        return Err(SagaxError::Protocol(
                            "HostColumns row count mismatch".to_owned(),
                        ));
                    }
                    let combined: Vec<Vec<ScalarValue>> = base_rows
                        .into_iter()
                        .zip(extra)
                        .map(|(mut b, e)| {
                            b.extend(e);
                            b
                        })
                        .collect();
                    self.scratch
                        .state
                        .record_op(op_index, rows_in, combined.len());
                    if let Some(step) = self.continue_stages_from(
                        prog,
                        stage_idx + 1,
                        combined,
                        &mut budget_left,
                        sink,
                    )? {
                        return Ok(step);
                    }
                    if self.pending_chunks.is_empty() && self.source_eof {
                        if let Some(step) =
                            self.finish_current_pipeline(prog, &mut budget_left, sink)?
                        {
                            return Ok(step);
                        }
                        continue;
                    }
                }
                PipeStageWait::WaitingPage { cursor } => {
                    let Some(inp) = input.take() else {
                        return Err(SagaxError::Protocol(
                            "expected ResumeInput page/batch/rows after NeedPage".to_owned(),
                        ));
                    };
                    match self.process_source_input(prog, inp, cursor, &mut budget_left, sink)? {
                        Some(step) => return Ok(step),
                        None => {
                            if self.source_eof
                                && self.pending_chunks.is_empty()
                                && let Some(step) =
                                    self.finish_current_pipeline(prog, &mut budget_left, sink)?
                            {
                                return Ok(step);
                            }
                            continue;
                        }
                    }
                }
                PipeStageWait::Idle => {}
            }

            // 1b. Drain any remaining buffered slices from an earlier oversized page/batch.
            if !self.pending_chunks.is_empty() {
                while let Some((rows, start_stage)) = self.pending_chunks.pop_front() {
                    if let Some(step) =
                        self.continue_stages_from(prog, start_stage, rows, &mut budget_left, sink)?
                    {
                        return Ok(step);
                    }
                }
                if self.source_eof {
                    if let Some(step) =
                        self.finish_current_pipeline(prog, &mut budget_left, sink)?
                    {
                        return Ok(step);
                    }
                    continue;
                }
            }

            // 2. Initialize pipeline sink state if starting a fresh pipeline.
            self.ensure_sink_initialized(prog)?;

            // 3. Check pipeline source to emit next NeedPage or consume BlockingBuffer.
            let pipe_idx = self.scratch.state.pipeline_idx;
            match &prog.pipelines[pipe_idx].source {
                PipelineSource::BlockingBuffer { buf_id, .. } => {
                    let pipe = &prog.pipelines[pipe_idx];
                    if pipe.stages.is_empty()
                        && let PipelineSink::Emit { mode } = pipe.sink
                    {
                        let is_nested = pipe
                            .output_schema
                            .last()
                            .is_some_and(|t| matches!(t, DataType::List(inner) if matches!(**inner, DataType::Tuple(_))));
                        self.wait = PipeStageWait::DrainingBufferEmit {
                            buf_id: *buf_id,
                            offset: 0,
                            mode,
                            is_nested,
                        };
                        continue;
                    }
                    let rows = core::mem::take(&mut self.scratch.buffers[*buf_id as usize]);
                    self.source_eof = true;
                    if let Some(step) =
                        self.continue_stages_from(prog, 0, rows, &mut budget_left, sink)?
                    {
                        return Ok(step);
                    }
                    if let Some(step) =
                        self.finish_current_pipeline(prog, &mut budget_left, sink)?
                    {
                        return Ok(step);
                    }
                }
                PipelineSource::KeyLookup {
                    collection,
                    key_param,
                    projection,
                    ..
                } => {
                    if let Some(inp) = input.take() {
                        match self.process_source_input(prog, inp, 0, &mut budget_left, sink)? {
                            Some(step) => return Ok(step),
                            None => {
                                if let Some(step) =
                                    self.finish_current_pipeline(prog, &mut budget_left, sink)?
                                {
                                    return Ok(step);
                                }
                                continue;
                            }
                        }
                    }
                    let keys = match &self.scratch.params[*key_param as usize] {
                        ScalarValue::List(items) => items.clone(),
                        single => vec![single.clone()],
                    };
                    self.wait = PipeStageWait::WaitingPage { cursor: 0 };
                    self.scratch.state.stats.steps_requested += 1;
                    return Ok(Step::NeedKeys(KeysRequest {
                        collection: *collection,
                        keys,
                        projection: projection.clone(),
                    }));
                }
                PipelineSource::Scan {
                    collection,
                    reverse,
                    ..
                } => {
                    if let Some(inp) = input.take() {
                        match self.process_source_input(prog, inp, 0, &mut budget_left, sink)? {
                            Some(step) => return Ok(step),
                            None => {
                                if self.source_eof
                                    && let Some(step) =
                                        self.finish_current_pipeline(prog, &mut budget_left, sink)?
                                {
                                    return Ok(step);
                                }
                                continue;
                            }
                        }
                    }
                    let cursor = self.page_cursor;
                    self.page_cursor += 1;
                    let req = PageRequest {
                        pipeline_idx: pipe_idx,
                        collection: Some(*collection),
                        index: None,
                        source_id: None,
                        projection: Arc::clone(&self.scratch.proj_arcs[pipe_idx]),
                        range: ScanRange {
                            reverse: *reverse,
                            ..ScanRange::default()
                        },
                        cursor,
                    };
                    self.wait = PipeStageWait::WaitingPage { cursor };
                    self.scratch.state.stats.steps_requested += 1;
                    return Ok(Step::NeedPage(req));
                }
                PipelineSource::IndexScan {
                    collection,
                    index,
                    reverse,
                    bound_params,
                    ..
                } => {
                    if let Some(inp) = input.take() {
                        match self.process_source_input(prog, inp, 0, &mut budget_left, sink)? {
                            Some(step) => return Ok(step),
                            None => {
                                if self.source_eof
                                    && let Some(step) =
                                        self.finish_current_pipeline(prog, &mut budget_left, sink)?
                                {
                                    return Ok(step);
                                }
                                continue;
                            }
                        }
                    }
                    let range = self.build_index_scan_range(*index, *bound_params, *reverse);
                    let cursor = self.page_cursor;
                    self.page_cursor += 1;
                    let req = PageRequest {
                        pipeline_idx: pipe_idx,
                        collection: Some(*collection),
                        index: Some(*index),
                        source_id: None,
                        projection: Arc::clone(&self.scratch.proj_arcs[pipe_idx]),
                        range,
                        cursor,
                    };
                    self.wait = PipeStageWait::WaitingPage { cursor };
                    self.scratch.state.stats.steps_requested += 1;
                    return Ok(Step::NeedPage(req));
                }
                PipelineSource::HostSource { source_id, .. } => {
                    if let Some(inp) = input.take() {
                        match self.process_source_input(prog, inp, 0, &mut budget_left, sink)? {
                            Some(step) => return Ok(step),
                            None => {
                                if self.source_eof
                                    && let Some(step) =
                                        self.finish_current_pipeline(prog, &mut budget_left, sink)?
                                {
                                    return Ok(step);
                                }
                                continue;
                            }
                        }
                    }
                    let cursor = self.page_cursor;
                    self.page_cursor += 1;
                    let req = PageRequest {
                        pipeline_idx: pipe_idx,
                        collection: None,
                        index: None,
                        source_id: Some(*source_id),
                        projection: Arc::clone(&self.scratch.empty_proj),
                        range: ScanRange::default(),
                        cursor,
                    };
                    self.wait = PipeStageWait::WaitingPage { cursor };
                    self.scratch.state.stats.steps_requested += 1;
                    return Ok(Step::NeedPage(req));
                }
                PipelineSource::KeptInput { .. } => {
                    if let Some(inp) = input.take() {
                        match self.process_source_input(prog, inp, 0, &mut budget_left, sink)? {
                            Some(step) => return Ok(step),
                            None => {
                                if self.source_eof
                                    && let Some(step) =
                                        self.finish_current_pipeline(prog, &mut budget_left, sink)?
                                {
                                    return Ok(step);
                                }
                                continue;
                            }
                        }
                    }
                    let cursor = self.page_cursor;
                    self.page_cursor += 1;
                    let req = PageRequest {
                        pipeline_idx: pipe_idx,
                        collection: None,
                        index: None,
                        source_id: None,
                        projection: Arc::clone(&self.scratch.empty_proj),
                        range: ScanRange::default(),
                        cursor,
                    };
                    self.wait = PipeStageWait::WaitingPage { cursor };
                    self.scratch.state.stats.steps_requested += 1;
                    return Ok(Step::NeedPage(req));
                }
            }
        }
    }

    fn build_index_scan_range(
        &self,
        index: IndexId,
        bound_params: Option<(u16, u16)>,
        reverse: bool,
    ) -> ScanRange {
        let mut range = ScanRange {
            reverse,
            ..ScanRange::default()
        };
        let Some((lo_p, hi_p)) = bound_params else {
            return range;
        };
        let lo_val = &self.scratch.params[lo_p as usize];
        let hi_val = &self.scratch.params[hi_p as usize];

        if let Some(kb) = &self.key_bounds {
            let lo_param = (!lo_val.is_null()).then(|| [scalar_as_param(lo_val)]);
            let hi_param = (!hi_val.is_null()).then(|| [scalar_as_param(hi_val)]);
            if let Ok(built) = kb.build_composite_bounds(
                index,
                lo_param.as_ref().map(|a| a.as_slice()),
                true,
                hi_param.as_ref().map(|a| a.as_slice()),
                true,
                reverse,
            ) {
                return built;
            }
        }

        if let ScalarValue::Bytes(b) = lo_val {
            range.lower = sagax_core::ScanBound::Included(b.clone());
        }
        if let ScalarValue::Bytes(b) = hi_val {
            range.upper = sagax_core::ScanBound::Included(b.clone());
        }
        range
    }
}

fn scalar_as_param<'a>(v: &'a ScalarValue) -> ParamValue<'a> {
    match v {
        ScalarValue::Null => ParamValue::Null,
        ScalarValue::Bool(b) => ParamValue::Bool(*b),
        ScalarValue::Int64(i) => ParamValue::Int64(*i),
        ScalarValue::Float64(f) => ParamValue::Float64(*f),
        ScalarValue::Timestamp(t) => ParamValue::Timestamp(*t),
        ScalarValue::String(s) => ParamValue::String(s.as_str()),
        ScalarValue::Bytes(b) => ParamValue::Bytes(b.as_slice()),
        _ => ParamValue::Null,
    }
}
