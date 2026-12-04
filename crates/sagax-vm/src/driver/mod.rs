//! Resumable bounded-budget pipeline driver with zero-alloc [`DriverScratch`] reuse.

mod cursor;
mod decode;
mod exec;
mod place;
mod pools;
use cursor::{InputCursor, PendingHold};
use pools::Slot;
mod scratch;
mod shared;
mod single_row;
mod sinks;
mod stages;
mod topk_rank;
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
pub use shared::DriverEnv;
use shared::Shared;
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
    WaitingPage,
    WaitingIndexDocs {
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
        /// Rows before this offset were charged to a budget already.
        admitted: usize,
        mode: SinkMode,
        is_nested: bool,
    },
    /// The budget ran out while draining the end of a pipeline: resume finishing it.
    FinishingPipeline,
    FinalizingSort {
        buf_id: u16,
        cursor: SortMergeCursor,
    },
    FinalizingAggregate {
        buf_id: u16,
        cursor: GroupFinalizeCursor,
    },
}

/// A spilled Grace join partition read back: its build table, its probe rows and how many of
/// them were probed.
pub(super) struct SpilledPartition {
    table: HashJoinTable,
    probe: Vec<(Vec<ScalarValue>, Vec<ScalarValue>)>,
    probed: usize,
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
pub struct PipelineDriver<'p> {
    program: Shared<'p, BytecodeProgram>,
    core: DriverCore<'p>,
}

/// Mutable execution state of a [`PipelineDriver`], separate from its program so methods can
/// borrow both at once.
pub(super) struct DriverCore<'p> {
    pub(super) params: &'p [ParamValue<'p>],
    pub(super) dialect: Shared<'p, dyn Dialect>,
    pub(super) layouts: Shared<'p, LayoutRegistry>,
    pub(super) fallback: Option<Shared<'p, dyn FallbackDecoder>>,
    pub(super) key_bounds: Option<Shared<'p, dyn KeyBounds>>,
    pub(super) ledger: Shared<'p, dyn Ledger>,
    pub(super) spill: Shared<'p, dyn SpillStore>,
    pub(super) scratch: Box<DriverScratch>,
    pub(super) join_tables: Vec<Option<HashJoinTable>>,
    pub(super) nest_states: Vec<Option<NestJoinState>>,
    pub(super) set_states: Vec<Option<SetOpState>>,
    pub(super) rf_states: Vec<Option<RankFusionState>>,
    pub(super) source_eof: bool,
    pub(super) page_cursor: u64,
    pub(super) scan_rows_seen: usize,
    /// Owned rows not yet admitted, each with the stage to resume at. Chunks are cut off the front
    /// as the budget allows, so no row is copied.
    pub(super) pending_chunks: VecDeque<(std::vec::IntoIter<Vec<ScalarValue>>, usize)>,
    pub(in crate::driver) cursor: Option<InputCursor>,
    pub(in crate::driver) pending_hold: Option<PendingHold>,
    pub(super) limit_seen: usize,
    pub(super) limit_emitted: usize,
    pub(super) soft_spill_budget: usize,
    pub(super) spilled_join_part: usize,
    /// The spilled join partition being probed, with the probe rows done so far.
    pub(super) spilled_join_open: Option<SpilledPartition>,
    pub(super) spilled_join_nulls_done: bool,
    pub(super) right_outer_drained: bool,
}

impl core::fmt::Debug for PipeStageWait {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Idle => f.write_str("Idle"),
            Self::WaitingPage => f.write_str("WaitingPage"),
            Self::WaitingIndexDocs { .. } => f.write_str("WaitingIndexDocs"),
            Self::WaitingKeysLookup { .. } => f.write_str("WaitingKeysLookup"),
            Self::WaitingHostStep { op_index, .. } => f
                .debug_struct("WaitingHostStep")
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

impl core::fmt::Debug for BlockingSinkState {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("BlockingSinkState")
    }
}

impl<'p> PipelineDriver<'p> {
    /// Construct a new driver for `program`, validating and borrowing `params` once at `start`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        program: Arc<BytecodeProgram>,
        params: &'p [ParamValue<'p>],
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
            Box::default(),
        )
    }

    /// Construct a driver reusing worker-owned [`DriverScratch`] and optional [`KeyBounds`].
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_scratch(
        program: Arc<BytecodeProgram>,
        params: &'p [ParamValue<'p>],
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
        scratch: Box<DriverScratch>,
    ) -> Result<Self> {
        let env = DriverEnv::owned(
            program, dialect, layouts, fallback, key_bounds, ledger, spill,
        );
        Self::with_env(env, params, simd, knobs, native, soft_spill_budget, scratch)
    }

    /// Construct a driver reading `env` (see [`DriverEnv::borrowed`] for a run that writes no
    /// reference count) and reusing worker-owned [`DriverScratch`].
    pub fn with_env(
        env: DriverEnv<'p>,
        params: &'p [ParamValue<'p>],
        simd: SimdTable,
        knobs: ExecutionKnobs,
        native: NativeHooks,
        soft_spill_budget: usize,
        mut scratch: Box<DriverScratch>,
    ) -> Result<Self> {
        let DriverEnv {
            program,
            dialect,
            layouts,
            fallback,
            key_bounds,
            ledger,
            spill,
        } = env;
        scratch.prepare_for_run(&program, params, knobs, native, simd)?;

        let join_tables = (0..program.num_join_tables).map(|_| None).collect();
        let nest_states = (0..program.num_nest_states).map(|_| None).collect();
        let set_states = (0..program.num_set_states)
            .map(|_| Some(SetOpState::new_with_ledger(Arc::clone(ledger.arc()))))
            .collect();
        let rf_states = (0..program.num_rf_states)
            .map(|_| Some(RankFusionState::new_with_ledger(Arc::clone(ledger.arc()))))
            .collect();

        let core = DriverCore {
            params,
            dialect,
            layouts,
            fallback,
            key_bounds,
            ledger,
            spill,
            scratch,
            join_tables,
            nest_states,
            set_states,
            rf_states,
            source_eof: false,
            page_cursor: 0,
            scan_rows_seen: 0,
            pending_chunks: VecDeque::new(),
            cursor: None,
            pending_hold: None,
            limit_seen: 0,
            limit_emitted: 0,
            soft_spill_budget,
            spilled_join_part: 0,
            spilled_join_open: None,
            spilled_join_nulls_done: false,
            right_outer_drained: false,
        };
        Ok(Self { program, core })
    }

    /// Recover the reusable [`DriverScratch`] back into a worker workspace after completion.
    pub fn into_scratch(self) -> Box<DriverScratch> {
        let mut scratch = self.core.scratch;
        // An abandoned run releases its blocking state (and ledger charges) here, not at the next run.
        scratch.active_sink = None;
        scratch.wait = PipeStageWait::Idle;
        scratch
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

    /// Number of owned copies of an argument made for a dialect call in this run (at most one per
    /// argument).
    pub fn param_cache_fills(&self) -> u64 {
        self.core.scratch.param_cache.fills()
    }

    /// Borrow accumulated filter stage selectivity observations.
    pub fn last_filter_selectivity(&self) -> &[f64] {
        &self.core.scratch.state.filter_last_selectivity
    }

    /// Run one bounded step of the query, returning the next [`Step`] for the host to fulfil.
    /// The page or batch is passed again on every call until `NeedPage` (see [`ResumeInput`]).
    pub fn resume(
        &mut self,
        input: Option<ResumeInput<'_>>,
        budget_rows: usize,
        sink: &mut dyn RowSink,
    ) -> Result<Step> {
        self.core.resume(&self.program, input, budget_rows, sink)
    }
}

impl DriverCore<'_> {
    /// Admit the pending rows a chunk at a time while budget is left, charging each chunk once.
    /// Returns the step when the sink stops inside a chunk.
    fn drain_pending_chunks(
        &mut self,
        prog: &BytecodeProgram,
        budget_left: &mut usize,
        sink: &mut dyn RowSink,
    ) -> Result<Option<Step>> {
        let cap = self.scratch.state.knobs.chunk_cap.max(1);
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
                self.run_chunk_through_stages(prog, Slot::Source, start_stage, false, sink)?
            {
                return Ok(Some(step));
            }
        }
        Ok(None)
    }

    fn resume(
        &mut self,
        prog: &BytecodeProgram,
        mut input: Option<ResumeInput<'_>>,
        budget_rows: usize,
        sink: &mut dyn RowSink,
    ) -> Result<Step> {
        let mut budget_left = budget_rows.max(1);
        let fresh = self.enter_input(&mut input)?;
        loop {
            self.scratch
                .state
                .record_peak_memory(self.ledger.used_bytes() as u64);
            if self.scratch.state.pipeline_idx >= prog.pipelines.len() {
                self.scratch.state.finalize_filter_stats();
                return Ok(Step::Done);
            }

            // 1. Resume any pending drain, blocking finalization, or async continuation first.
            match core::mem::replace(&mut self.scratch.wait, PipeStageWait::Idle) {
                PipeStageWait::FinishingPipeline => {
                    // Rows a drain left pending go first (step 1b), then the finish resumes.
                    if self.pending_chunks.is_empty() {
                        if let Some(step) =
                            self.finish_current_pipeline(prog, &mut budget_left, sink)?
                        {
                            return Ok(step);
                        }
                        continue;
                    }
                }
                PipeStageWait::FinalizingSort { buf_id, mut cursor } => {
                    let take = budget_left.max(1);
                    let buf = &mut self.scratch.buffers[buf_id as usize];
                    let (done, worked) = cursor.next_batch(take, buf)?;
                    budget_left = budget_left.saturating_sub(worked);
                    self.scratch
                        .state
                        .record_peak_memory(cursor.peak_held_bytes() as u64);
                    if !done {
                        self.scratch.wait = PipeStageWait::FinalizingSort { buf_id, cursor };
                        return Ok(Step::Yield);
                    }
                    self.scratch.state.record_spill(cursor.spill_bytes());
                    self.advance_pipeline();
                    continue;
                }
                PipeStageWait::FinalizingAggregate { buf_id, mut cursor } => {
                    let take = budget_left.max(1);
                    let buf = &mut self.scratch.buffers[buf_id as usize];
                    let (done, worked) = cursor.next_batch(take, &*self.dialect, buf)?;
                    budget_left = budget_left.saturating_sub(worked);
                    self.scratch
                        .state
                        .record_peak_memory(cursor.peak_held_bytes() as u64);
                    if !done {
                        self.scratch.wait = PipeStageWait::FinalizingAggregate { buf_id, cursor };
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
                    let stats = &mut self.scratch.state.stats;
                    while offset < pending_rows.len() {
                        let status = emit_one_slice(sink, &pending_rows[offset], mode, is_nested)?;
                        offset += 1;
                        stats.total_rows_out += 1;
                        if status == SinkStatus::Full {
                            self.scratch.wait = PipeStageWait::DrainingEmit {
                                pending_rows,
                                offset,
                                mode,
                                is_nested,
                            };
                            return Ok(Step::Yield);
                        }
                    }
                    if self.can_finish() {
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
                    mut admitted,
                    mode,
                    is_nested,
                } => {
                    let cap = self.scratch.state.knobs.chunk_cap.max(1);
                    let buf = &self.scratch.buffers[buf_id as usize];
                    let stats = &mut self.scratch.state.stats;
                    let buf_len = buf.len();
                    while offset < buf_len {
                        if offset >= admitted {
                            if budget_left == 0 {
                                self.scratch.wait = PipeStageWait::DrainingBufferEmit {
                                    buf_id,
                                    offset,
                                    admitted,
                                    mode,
                                    is_nested,
                                };
                                return Ok(Step::Yield);
                            }
                            let n = cap.min(buf_len - offset);
                            admitted = offset + n;
                            budget_left = budget_left.saturating_sub(n);
                        }
                        while offset < admitted {
                            let status = emit_one_slice(sink, &buf[offset], mode, is_nested)?;
                            offset += 1;
                            stats.total_rows_out += 1;
                            if status == SinkStatus::Full {
                                self.scratch.wait = PipeStageWait::DrainingBufferEmit {
                                    buf_id,
                                    offset,
                                    admitted,
                                    mode,
                                    is_nested,
                                };
                                return Ok(Step::Yield);
                            }
                        }
                    }
                    if let Some(step) =
                        self.finish_current_pipeline(prog, &mut budget_left, sink)?
                    {
                        return Ok(step);
                    }
                    continue;
                }
                PipeStageWait::WaitingIndexDocs { requested_keys } => {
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
                    if let Some(step) = self.admit_owned_rows(prog, rows, &mut budget_left, sink)? {
                        return Ok(step);
                    }
                    if self.input_open() {
                        return Ok(Step::Yield);
                    }
                    if self.can_finish()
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
                    if let Some(step) =
                        self.continue_stages_from(prog, stage_idx + 1, &out_rows, sink)?
                    {
                        return Ok(step);
                    }
                    if self.input_open() {
                        return Ok(Step::Yield);
                    }
                    if self.can_finish() {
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
                    if let Some(step) =
                        self.continue_stages_from(prog, stage_idx + 1, &combined, sink)?
                    {
                        return Ok(step);
                    }
                    if self.input_open() {
                        return Ok(Step::Yield);
                    }
                    if self.can_finish() {
                        if let Some(step) =
                            self.finish_current_pipeline(prog, &mut budget_left, sink)?
                        {
                            return Ok(step);
                        }
                        continue;
                    }
                }
                PipeStageWait::WaitingPage => {
                    let Some(inp) = input.take() else {
                        return Err(SagaxError::Protocol(
                            "expected ResumeInput page/batch/rows after NeedPage".to_owned(),
                        ));
                    };
                    match self.process_source_input(prog, inp, fresh, &mut budget_left, sink)? {
                        Some(step) => return Ok(step),
                        None => {
                            if self.can_finish()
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
                if let Some(step) = self.drain_pending_chunks(prog, &mut budget_left, sink)? {
                    return Ok(step);
                }
                if !self.pending_chunks.is_empty() {
                    return Ok(Step::Yield);
                }
                if self.can_finish() {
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
                        self.scratch.wait = PipeStageWait::DrainingBufferEmit {
                            buf_id: *buf_id,
                            offset: 0,
                            admitted: 0,
                            mode,
                            is_nested,
                        };
                        continue;
                    }
                    let rows = core::mem::take(&mut self.scratch.buffers[*buf_id as usize]);
                    self.source_eof = true;
                    if !rows.is_empty() {
                        // Admitted chunk by chunk, each gated and charged by the pending drain.
                        self.pending_chunks.push_back((rows.into_iter(), 0));
                        continue;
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
                        match self.process_source_input(prog, inp, fresh, &mut budget_left, sink)? {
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
                    let keys = match self.params[*key_param as usize] {
                        ParamValue::List(items) => items.to_vec(),
                        single => vec![single.to_owned()],
                    };
                    self.scratch.wait = PipeStageWait::WaitingPage;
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
                        match self.process_source_input(prog, inp, fresh, &mut budget_left, sink)? {
                            Some(step) => return Ok(step),
                            None => {
                                if self.can_finish()
                                    && let Some(step) =
                                        self.finish_current_pipeline(prog, &mut budget_left, sink)?
                                {
                                    return Ok(step);
                                }
                                continue;
                            }
                        }
                    }
                    if self.can_finish() {
                        if let Some(step) =
                            self.finish_current_pipeline(prog, &mut budget_left, sink)?
                        {
                            return Ok(step);
                        }
                        continue;
                    }
                    let range = self.page_range(None, None, *reverse)?;
                    let cursor = self.page_cursor;
                    self.page_cursor += 1;
                    let req = PageRequest {
                        pipeline_idx: pipe_idx,
                        collection: Some(*collection),
                        index: None,
                        source_id: None,
                        projection: Arc::clone(&self.scratch.proj_arcs[pipe_idx]),
                        range,
                        cursor,
                    };
                    self.scratch.wait = PipeStageWait::WaitingPage;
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
                        match self.process_source_input(prog, inp, fresh, &mut budget_left, sink)? {
                            Some(step) => return Ok(step),
                            None => {
                                if self.can_finish()
                                    && let Some(step) =
                                        self.finish_current_pipeline(prog, &mut budget_left, sink)?
                                {
                                    return Ok(step);
                                }
                                continue;
                            }
                        }
                    }
                    if self.can_finish() {
                        if let Some(step) =
                            self.finish_current_pipeline(prog, &mut budget_left, sink)?
                        {
                            return Ok(step);
                        }
                        continue;
                    }
                    let range = self.page_range(Some(*index), *bound_params, *reverse)?;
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
                    self.scratch.wait = PipeStageWait::WaitingPage;
                    self.scratch.state.stats.steps_requested += 1;
                    return Ok(Step::NeedPage(req));
                }
                PipelineSource::HostSource { source_id, .. } => {
                    if let Some(inp) = input.take() {
                        match self.process_source_input(prog, inp, fresh, &mut budget_left, sink)? {
                            Some(step) => return Ok(step),
                            None => {
                                if self.can_finish()
                                    && let Some(step) =
                                        self.finish_current_pipeline(prog, &mut budget_left, sink)?
                                {
                                    return Ok(step);
                                }
                                continue;
                            }
                        }
                    }
                    if self.can_finish() {
                        if let Some(step) =
                            self.finish_current_pipeline(prog, &mut budget_left, sink)?
                        {
                            return Ok(step);
                        }
                        continue;
                    }
                    let range = self.page_range(None, None, false)?;
                    let cursor = self.page_cursor;
                    self.page_cursor += 1;
                    let req = PageRequest {
                        pipeline_idx: pipe_idx,
                        collection: None,
                        index: None,
                        source_id: Some(*source_id),
                        projection: Arc::clone(&self.scratch.empty_proj),
                        range,
                        cursor,
                    };
                    self.scratch.wait = PipeStageWait::WaitingPage;
                    self.scratch.state.stats.steps_requested += 1;
                    return Ok(Step::NeedPage(req));
                }
                PipelineSource::KeptInput { .. } => {
                    if let Some(inp) = input.take() {
                        match self.process_source_input(prog, inp, fresh, &mut budget_left, sink)? {
                            Some(step) => return Ok(step),
                            None => {
                                if self.can_finish()
                                    && let Some(step) =
                                        self.finish_current_pipeline(prog, &mut budget_left, sink)?
                                {
                                    return Ok(step);
                                }
                                continue;
                            }
                        }
                    }
                    if self.can_finish() {
                        if let Some(step) =
                            self.finish_current_pipeline(prog, &mut budget_left, sink)?
                        {
                            return Ok(step);
                        }
                        continue;
                    }
                    let range = self.page_range(None, None, false)?;
                    let cursor = self.page_cursor;
                    self.page_cursor += 1;
                    let req = PageRequest {
                        pipeline_idx: pipe_idx,
                        collection: None,
                        index: None,
                        source_id: None,
                        projection: Arc::clone(&self.scratch.empty_proj),
                        range,
                        cursor,
                    };
                    self.scratch.wait = PipeStageWait::WaitingPage;
                    self.scratch.state.stats.steps_requested += 1;
                    return Ok(Step::NeedPage(req));
                }
            }
        }
    }

    /// The range of this pipeline's scan, built at its first page request and shared by
    /// `Arc::clone` afterwards. Refills in place when the host dropped its old request.
    fn page_range(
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
