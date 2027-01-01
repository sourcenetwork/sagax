//! Resumable bounded-budget pipeline driver with zero-alloc [`DriverScratch`] reuse.

mod agg_sink;
mod cursor;
mod decode;
mod decode_masked;
mod exec;
mod join;
#[cfg(test)]
mod pack_tests;
mod pools;
mod row_program;
mod scratch;
mod shared;
mod single_row;
mod sinks;
mod stage_resume;
mod stages;
mod topk_rank;
mod types;

use std::collections::VecDeque;
use std::sync::Arc;

use sagax_core::{
    DataType, Dialect, KeyBounds, Ledger, NullOrder, ParamValue, Result, RunStats, SagaxError,
    ScalarValue, SortDir, SpillStore,
};
use sagax_data::{FallbackDecoder, LayoutRegistry};
use sagax_plan::{JoinKind, SinkMode};
use sagax_simd::SimdTable;

use crate::handle::Shared;
use pools::Slot;
pub use row_program::{input_form, walk_shape_of};
pub use scratch::{DEFAULT_WORKSPACE_RETAINED_BYTES, DriverScratch};
pub use shared::DriverEnv;
pub use single_row::{
    eval_single_row_filter, eval_single_row_filter_with, eval_single_row_filter_with_access,
};
use types::emit_one_slice;
pub use types::{
    AccessGateMode, AccessMaskRequest, DocIdSink, HostStepRequest, KeySink, KeysRequest,
    MemoryRowSink, PageRequest, ResumeInput, RowSink, SinkStatus, Step,
};

use crate::blocking::{
    BoundedTopK, DistinctState, ExternalHashGroupBy, ExternalSort, GroupFinalizeCursor, JoinTable,
    NestJoinState, RankFusionState, SetOpState, SortMergeCursor,
};
use crate::bytecode::{BytecodeProgram, PipelineSink, PipelineSource};
use crate::state::{ExecutionKnobs, NativeHooks};

pub(super) enum PipeStageWait<'p> {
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
    WaitingAccessMask {
        op_index: u16,
        slot: Slot,
        stage_idx: usize,
        skip_gate_stage: Option<usize>,
        rows_in: usize,
        borrowed_id_col: Option<u16>,
        candidate_count: usize,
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
        cursor: SortMergeCursor<'p>,
    },
    FinalizingAggregate {
        buf_id: u16,
        cursor: GroupFinalizeCursor<'p>,
    },
    /// The run returned an error and is over: every later call returns a copy of it (see
    /// [`PipelineDriver::resume`]).
    Failed(Box<SagaxError>),
    /// The aggregate sink on the group table emits its groups into buffer `buf_id`.
    FinalizingGroup {
        buf_id: u16,
        sink: Box<agg_sink::GroupSink>,
    },
}

pub(super) enum BlockingSinkState<'p> {
    Sort(ExternalSort<'p>, Vec<(SortDir, NullOrder)>, u16),
    TopK(BoundedTopK<'p>, Vec<(SortDir, NullOrder)>),
    /// A `TopK` without a limit: a spilling sort, `offset` rows dropped at the merge, and a
    /// running arrival number appended to the tie key so equal keys keep input order.
    TopKUnlimited(ExternalSort<'p>, Vec<(SortDir, NullOrder)>, usize, u64),
    /// An aggregate that keeps group members.
    Aggregate(ExternalHashGroupBy<'p>),
    /// Every other aggregate, on the group table.
    Group(Box<agg_sink::GroupSink>),
    HashBuild(Box<JoinTable>),
    NestChild(NestJoinState<'p>, bool, Option<usize>, usize),
    Distinct(DistinctState<'p>),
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
    pub(super) scratch: Box<DriverScratch<'p>>,
    pub(super) join_tables: Vec<Option<Box<JoinTable>>>,
    pub(super) nest_states: Vec<Option<NestJoinState<'p>>>,
    pub(super) set_states: Vec<Option<SetOpState<'p>>>,
    pub(super) rf_states: Vec<Option<RankFusionState<'p>>>,
    pub(super) source_eof: bool,
    pub(super) page_cursor: u64,
    pub(super) scan_rows_seen: usize,
    /// Owned rows not yet admitted, each with the stage to resume at. Chunks are cut off the front
    /// as the budget allows, so no row is copied.
    pub(super) pending_chunks: VecDeque<(std::vec::IntoIter<Vec<ScalarValue>>, usize)>,
    /// Stage index of the highest filled `Limit` in the current pipeline, if any. Stops source
    /// admission and stages strictly below it while letting stages at or above it finish.
    pub(super) limit_stopped_at: Option<usize>,
    /// Whether upfront `DenyAll` / `LIMIT 0` checks already ran for the current pipeline.
    pub(super) pipeline_checked: bool,
    pub(super) started: bool,
    pub(super) soft_spill_budget: usize,
    pub(super) access_mode: AccessGateMode,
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
        scratch: Box<DriverScratch<'static>>,
    ) -> Result<Self> {
        let env = DriverEnv::owned(
            program, dialect, layouts, fallback, key_bounds, ledger, spill,
        );
        Self::with_env(env, params, simd, knobs, native, soft_spill_budget, scratch)
    }

    /// Recover the reusable [`DriverScratch`] back into a worker workspace after completion.
    pub fn into_scratch(mut self) -> Box<DriverScratch<'static>> {
        // An abandoned run releases its blocking state (and ledger charges) here, not at the next run.
        self.core.release_join_state();
        self.core.scratch.into_idle()
    }

    /// Swap the context native stages are called with at a step boundary.
    pub fn set_native_hooks(&mut self, hooks: NativeHooks) {
        self.core.scratch.state.set_native_hooks(hooks);
    }

    /// Tell the run which stages of its plan have a native entry and how many rows each needs,
    /// before any code is loaded. The table's rows are charged to `ledger`.
    pub fn set_native_plan(
        &mut self,
        ledger: &Arc<dyn Ledger>,
        stages: &[sagax_data::native::NativeStage],
    ) -> Result<()> {
        self.core.scratch.state.native.set_plan(ledger, stages)
    }

    /// Switch the run to native code at a step boundary: load the entries of one kernel. The run's
    /// state is not touched, so the next stage call reads the same chunks either way.
    pub fn load_native<I>(
        &mut self,
        ledger: &Arc<dyn Ledger>,
        ctx: sagax_data::native::NativeCtx,
        entries: I,
    ) -> Result<()>
    where
        I: ExactSizeIterator<Item = crate::state::StageEntry>,
    {
        self.core.scratch.state.native.load(ledger, ctx, entries)
    }

    /// Whether the run met an interpreted chunk at least as wide as the chunk size an entry of its
    /// plan needs: the run-local part of the request test.
    pub fn wide_chunk_seen(&self) -> bool {
        self.core.scratch.state.native.wide_seen()
    }

    /// Switch the run back to the interpreter at a step boundary.
    pub fn unload_native(&mut self) {
        self.core.scratch.state.native.unload();
    }

    /// The sampler of this driver's scratch, which the single-document path times its call with.
    pub fn sampler(&mut self) -> &mut crate::gate::Sampler {
        &mut self.core.scratch.state.sampler
    }

    /// As [`PipelineDriver::resume`], counting the call as one interpreted kernel call and timing
    /// it when the sampler says so. The caller passes `interpreted` as true only for a run that
    /// holds no native entry.
    pub fn resume_counted(
        &mut self,
        input: Option<ResumeInput<'_>>,
        budget_rows: usize,
        sink: &mut dyn RowSink,
        interpreted: bool,
    ) -> Result<Step> {
        if !interpreted {
            return self.resume(input, budget_rows, sink);
        }
        let start = self.core.scratch.state.sampler.start();
        let res = self.resume(input, budget_rows, sink);
        let c = crate::gate::finish(start);
        let stats = &mut self.core.scratch.state.stats;
        stats.kernel_calls += c.kernel_calls;
        stats.sampled_calls += c.sampled_calls;
        stats.sampled_cycles += c.sampled_cycles;
        res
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

    /// Configure how [`sagax_plan::PlanNode::AccessGate`] behaves for this run.
    ///
    /// Must be called before the first [`Self::resume`]; changing the access mode mid-run returns
    /// [`SagaxError::Protocol`].
    pub fn set_access_mode(&mut self, mode: AccessGateMode) -> Result<()> {
        if self.core.started {
            return Err(SagaxError::Protocol(
                "set_access_mode must be called before the first resume".to_owned(),
            ));
        }
        self.core.access_mode = mode;
        Ok(())
    }

    /// Current [`AccessGateMode`] of this run.
    pub fn access_mode(&self) -> AccessGateMode {
        self.core.access_mode
    }

    /// Borrow the active candidate row IDs awaiting a bitmask after [`Step::NeedAccessMask`].
    /// Empty when no access mask step is pending.
    pub fn pending_access_ids(&self) -> &[u64] {
        match self.core.scratch.wait {
            PipeStageWait::WaitingAccessMask {
                slot,
                borrowed_id_col: Some(col),
                candidate_count,
                ..
            } => {
                let pipe_idx = self.core.scratch.state.pipeline_idx;
                self.core
                    .scratch
                    .pools
                    .chunk_ref(pipe_idx, slot)
                    .columns
                    .get(col as usize)
                    .and_then(|c| c.as_u64_slice(candidate_count))
                    .unwrap_or(&[])
            }
            PipeStageWait::WaitingAccessMask {
                borrowed_id_col: None,
                ..
            } => self.core.scratch.access_ids.as_slice(),
            _ => &[],
        }
    }

    /// Run one bounded step of the query, returning the next [`Step`] for the host to fulfil.
    /// The page or batch is passed again on every call until `NeedPage` (see [`ResumeInput`]).
    ///
    /// A call that returns an error ends the run: every later call returns that same error, and
    /// none reads its input or changes the run. A host that wants to go on with a corrected input
    /// starts a new run. The rows of the pages the run accepted before the error stay with the
    /// sink that took them, and nothing more is emitted.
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
    /// The chunk row cap of this run, in `1..=DEFAULT_CHUNK_CAP` (`ExecutionKnobs::validate` checks
    /// it at the run's start).
    #[inline]
    pub(super) fn chunk_cap(&self) -> usize {
        self.scratch.state.knobs.chunk_cap
    }

    /// One call of the run: the steps below, then the pack is handed on whatever step they
    /// return, since the host may release the input once the call returns.
    ///
    /// An error ends the run: it is kept, and every later call returns a copy of it. The pack and
    /// the lent chunks are dropped with it, so no view of this call's input outlives the call.
    fn resume(
        &mut self,
        prog: &BytecodeProgram,
        input: Option<ResumeInput<'_>>,
        budget_rows: usize,
        sink: &mut dyn RowSink,
    ) -> Result<Step> {
        let step = match self.resume_steps(prog, input, budget_rows, sink) {
            Ok(step) => step,
            Err(err) => return Err(self.fail(err)),
        };
        if let Err(err) = self.hand_on_pack(prog) {
            return Err(self.fail(err));
        }
        Ok(step)
    }

    /// End the run with `err`, which is returned again by every later call.
    #[cold]
    fn fail(&mut self, err: SagaxError) -> SagaxError {
        self.clear_pack();
        self.scratch.release_lent();
        self.scratch.access_ids.clear();
        self.scratch.wait = PipeStageWait::Failed(Box::new(err.clone()));
        err
    }

    fn resume_steps(
        &mut self,
        prog: &BytecodeProgram,
        mut input: Option<ResumeInput<'_>>,
        budget_rows: usize,
        sink: &mut dyn RowSink,
    ) -> Result<Step> {
        self.started = true;
        let mut budget_left = budget_rows.max(1);
        self.scratch.join.allowance = budget_left;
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
                    // Probes and rows a drain left pending go first (steps 1a and 1b), then the
                    // finish resumes.
                    if self.pending_chunks.is_empty() && self.scratch.join.holds.is_empty() {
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
                PipeStageWait::FinalizingGroup { buf_id, sink } => {
                    match self.finalize_group(buf_id, sink, &mut budget_left)? {
                        Some(sink) => {
                            self.scratch.wait = PipeStageWait::FinalizingGroup { buf_id, sink };
                            return Ok(Step::Yield);
                        }
                        None => {
                            self.advance_pipeline();
                            continue;
                        }
                    }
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
                    let cap = self.chunk_cap();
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
                    if let Some(step) = self.resume_index_docs(
                        prog,
                        &mut input,
                        requested_keys,
                        &mut budget_left,
                        sink,
                    )? {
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
                    if let Some(step) = self.resume_keys_lookup(
                        prog,
                        &mut input,
                        left_rows,
                        left_key_col,
                        kind,
                        stage_idx,
                        sink,
                    )? {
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
                    if let Some(step) = self
                        .resume_host_step(prog, &mut input, op_index, base_rows, stage_idx, sink)?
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
                PipeStageWait::WaitingAccessMask {
                    op_index,
                    slot,
                    stage_idx,
                    skip_gate_stage,
                    rows_in,
                    borrowed_id_col: _,
                    candidate_count,
                } => {
                    if let Some(step) = self.resume_access_mask(
                        prog,
                        &mut input,
                        op_index,
                        slot,
                        stage_idx,
                        skip_gate_stage,
                        rows_in,
                        candidate_count,
                        sink,
                    )? {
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
                // `enter_input` returned the error before this point.
                PipeStageWait::Failed(err) => return Err(*err),
                PipeStageWait::Idle => {}
            }

            // 1a. Continue a probe that stopped inside an owned chunk; one inside a chunk of the
            // host's input continues with that input (`emit_held`).
            if self
                .scratch
                .join
                .holds
                .last()
                .is_some_and(|h| !h.input_bound)
            {
                if let Some(step) = self.resume_join_hold(prog, false, sink)? {
                    return Ok(step);
                }
                continue;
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

            // Once per pipeline, check upfront `DenyAll` (no row leaves the run regardless of
            // whether the plan has a gate) and upfront `LIMIT 0` (when the pipeline has a Limit).
            if !self.pipeline_checked {
                self.pipeline_checked = true;
                if self.access_mode == AccessGateMode::DenyAll {
                    let _ = input.take();
                    self.release_join_state();
                    self.scratch.state.pipeline_idx = prog.pipelines.len();
                    self.scratch.state.finalize_filter_stats();
                    return Ok(Step::Done);
                }
                let pipe_now = &prog.pipelines[self.scratch.state.pipeline_idx];
                if pipe_now.has_limit
                    && !self.source_eof
                    && let Some(lim_stage) = self.pipeline_upfront_zero_limit_stage(pipe_now)
                {
                    if let PipelineSource::BlockingBuffer { buf_id, .. } = pipe_now.source {
                        self.scratch.buffers[buf_id as usize].clear();
                    }
                    let _ = input.take();
                    self.source_eof = true;
                    self.limit_stopped_at = Some(lim_stage);
                    if let Some(step) =
                        self.finish_current_pipeline(prog, &mut budget_left, sink)?
                    {
                        return Ok(step);
                    }
                    continue;
                }
            }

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
                                self.source_eof = true;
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
                PipelineSource::HostSource { .. } | PipelineSource::KeptInput { .. } => {
                    let source_id = match &prog.pipelines[pipe_idx].source {
                        PipelineSource::HostSource { source_id, .. } => Some(*source_id),
                        _ => None,
                    };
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
                        source_id,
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
}
