//! Resumable effect-protocol driver (`resume` -> `Step` -> host fulfilment).
//!
//! A call to [`PipelineDriver::resume`] runs synchronously over at most one page/batch
//! and one row budget, drops any transient state before returning, and never awaits,
//! locks, or performs I/O itself.

mod exec;
mod stages;

use std::collections::VecDeque;
use std::sync::Arc;

use rapidhash::RapidHashMap;

use sagax_core::{
    CollectionId, Dialect, FieldId, HostStepId, IndexId, Ledger, NullOrder, ParamValue, Result,
    RunStats, SagaxError, ScalarValue, ScanRange, SortDir, SourceId, SpillStore,
};
use sagax_data::{ColumnBatch, FallbackDecoder, LayoutRegistry, RowPage};
use sagax_plan::JoinKind;
use sagax_simd::SimdTable;

use crate::blocking::{
    BoundedTopK, DistinctState, ExternalHashGroupBy, ExternalSort, HashJoinTable, HashableKey,
    NestJoinState, RankFusionState, SetOpState,
};
use crate::bytecode::{BytecodeProgram, PipelineSink, PipelineSource};
use crate::state::{ExecutionKnobs, NativeHooks, PipelineState};

/// Backpressure response from the host [`RowSink`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SinkStatus {
    /// Sink accepted the value and has buffer space remaining.
    Ok,
    /// Sink byte buffer reached capacity; pipeline must yield so host can flush.
    Full,
}

/// Host output sink receiving produced rows, keys, document ids, or streamed nested lists.
pub trait RowSink {
    /// Emit one output row of [`ScalarValue`]s.
    fn emit_row(&mut self, row: &[ScalarValue]) -> Result<SinkStatus>;

    /// Open a streamed nested child list within the current parent row (optional).
    fn open_list(&mut self) -> Result<()> {
        Ok(())
    }

    /// Close the current streamed nested child list (optional).
    fn close_list(&mut self) -> Result<()> {
        Ok(())
    }
}

/// In-memory [`RowSink`] collecting emitted rows for tests and small queries.
#[derive(Debug, Default)]
pub struct MemoryRowSink {
    /// Emitted rows.
    pub rows: Vec<Vec<ScalarValue>>,
    /// Optional row cap simulating sink backpressure (`Full` every `yield_every` rows).
    pub yield_every: Option<usize>,
    since_yield: usize,
}

impl MemoryRowSink {
    /// Create an unbounded [`MemoryRowSink`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a [`MemoryRowSink`] returning [`SinkStatus::Full`] after every `n` rows.
    pub fn with_yield_every(n: usize) -> Self {
        Self {
            rows: Vec::new(),
            yield_every: Some(n.max(1)),
            since_yield: 0,
        }
    }
}

impl RowSink for MemoryRowSink {
    fn emit_row(&mut self, row: &[ScalarValue]) -> Result<SinkStatus> {
        self.rows.push(row.to_vec());
        if let Some(limit) = self.yield_every {
            self.since_yield += 1;
            if self.since_yield >= limit {
                self.since_yield = 0;
                return Ok(SinkStatus::Full);
            }
        }
        Ok(SinkStatus::Ok)
    }
}

/// Sink capturing `(key_bytes, doc_id_bytes)` entries for index upkeep/backfill.
#[derive(Debug, Default)]
pub struct KeySink {
    /// Emitted `(key, doc_id)` pairs.
    pub entries: Vec<(Vec<u8>, Vec<u8>)>,
}

impl RowSink for KeySink {
    fn emit_row(&mut self, row: &[ScalarValue]) -> Result<SinkStatus> {
        let key = match row.first() {
            Some(ScalarValue::Bytes(b)) => b.clone(),
            Some(ScalarValue::String(s)) => s.as_bytes().to_vec(),
            _ => Vec::new(),
        };
        let doc_id = match row.get(1) {
            Some(ScalarValue::Bytes(b)) => b.clone(),
            Some(ScalarValue::String(s)) => s.as_bytes().to_vec(),
            _ => Vec::new(),
        };
        self.entries.push((key, doc_id));
        Ok(SinkStatus::Ok)
    }
}

/// Sink capturing target document identifiers for update/delete/truncate/GC.
#[derive(Debug, Default)]
pub struct DocIdSink {
    /// Matching document identifiers.
    pub doc_ids: Vec<ScalarValue>,
}

impl RowSink for DocIdSink {
    fn emit_row(&mut self, row: &[ScalarValue]) -> Result<SinkStatus> {
        self.doc_ids
            .push(row.first().cloned().unwrap_or(ScalarValue::Null));
        Ok(SinkStatus::Ok)
    }
}

/// Request asking the host to deliver one page of rows or column batch.
#[derive(Clone, Debug)]
pub struct PageRequest {
    /// Pipeline index requesting the page.
    pub pipeline_idx: usize,
    /// Target collection (or `None` for `HostSource`).
    pub collection: Option<CollectionId>,
    /// Target index if `IndexScan`.
    pub index: Option<IndexId>,
    /// Host source id if `HostSource`.
    pub source_id: Option<SourceId>,
    /// Fields needed by the pipeline.
    pub projection: Vec<FieldId>,
    /// Optional ordered scan range.
    pub range: ScanRange,
    /// Cursor token tracking host scan progress (`0` on initial request).
    pub cursor: u64,
}

/// Request asking the host for batched point lookups (`NeedKeys`).
#[derive(Clone, Debug)]
pub struct KeysRequest {
    /// Target collection.
    pub collection: CollectionId,
    /// Keys to look up in a single host batch.
    pub keys: Vec<ScalarValue>,
    /// Fields to return per key.
    pub projection: Vec<FieldId>,
}

/// Request asking the host to run a per-page host step (ACP, lens migration, tokenizer).
#[derive(Clone, Debug)]
pub struct HostStepRequest {
    /// Registered host step id.
    pub step_id: HostStepId,
    /// Rows passed to the host step for this chunk.
    pub rows: Vec<Vec<ScalarValue>>,
}

/// Effect returned by [`PipelineDriver::resume`] telling the host what to do next.
#[derive(Debug)]
pub enum Step {
    /// Pipeline needs the next page of rows or column batch.
    NeedPage(PageRequest),
    /// Pipeline needs batched key lookups fulfilled.
    NeedKeys(KeysRequest),
    /// Pipeline needs a host step executed over the attached chunk rows.
    Host(HostStepRequest),
    /// Work budget or sink capacity reached; host should flush/yield and call `resume(None, ...)`.
    Yield,
    /// Query finished; all rows emitted to sink.
    Done,
}

/// Input returned by the host in response to the preceding [`Step`].
pub enum ResumeInput<'a> {
    /// Row-store page bytes decoded via declared [`LayoutRegistry`].
    Page(RowPage<'a>),
    /// Column-store lent Arrow-compatible batch.
    Batch(ColumnBatch<'a>),
    /// Pre-decoded rows matching the source projection (for `HostSource`, `KeptInput`, or test hosts).
    DecodedRows {
        /// Rows matching source schema.
        rows: Vec<Vec<ScalarValue>>,
        /// `true` if this is the final page of the source.
        eof: bool,
    },
    /// Keyed lookup results paired with the requested keys.
    Keys(Vec<(ScalarValue, Vec<ScalarValue>)>),
    /// Appended columns returned from [`Step::Host`].
    HostColumns(Vec<Vec<ScalarValue>>),
}

pub(super) enum PipeStageWait {
    Idle,
    WaitingPage {
        cursor: u64,
    },
    WaitingKeysLookup {
        left_rows: Vec<Vec<ScalarValue>>,
        left_key_col: u16,
        kind: JoinKind,
        stage_idx: usize,
    },
    WaitingHostStep {
        base_rows: Vec<Vec<ScalarValue>>,
        stage_idx: usize,
    },
    DrainingEmit {
        pending_rows: Vec<Vec<ScalarValue>>,
        offset: usize,
    },
    DrainingBufferEmit {
        buf_id: u16,
        offset: usize,
    },
}

pub(super) enum BlockingSinkState {
    Sort(ExternalSort, Vec<(SortDir, NullOrder)>),
    TopK(BoundedTopK, Vec<(SortDir, NullOrder)>),
    Aggregate(ExternalHashGroupBy),
    HashBuild(HashJoinTable),
    NestChild(NestJoinState, bool, Option<usize>),
    Distinct(DistinctState),
}

/// Resumable pipeline state machine executing a [`BytecodeProgram`] over pages and budgets.
pub struct PipelineDriver {
    pub(super) program: Arc<BytecodeProgram>,
    pub(super) params: Vec<ScalarValue>,
    pub(super) state: PipelineState,
    pub(super) dialect: Arc<dyn Dialect>,
    pub(super) layouts: Arc<LayoutRegistry>,
    pub(super) fallback: Option<Arc<dyn FallbackDecoder>>,
    pub(super) ledger: Arc<dyn Ledger>,
    pub(super) spill: Arc<dyn SpillStore>,
    pub(super) simd: SimdTable,
    pub(super) buffers: Vec<Vec<Vec<ScalarValue>>>,
    pub(super) join_tables: Vec<Option<HashJoinTable>>,
    pub(super) nest_states: Vec<Option<NestJoinState>>,
    pub(super) set_states: Vec<Option<SetOpState>>,
    pub(super) rf_states: Vec<Option<RankFusionState>>,
    pub(super) active_sink: Option<BlockingSinkState>,
    pub(super) wait: PipeStageWait,
    pub(super) source_eof: bool,
    pub(super) page_cursor: u64,
    pub(super) pending_chunks: VecDeque<(Vec<Vec<ScalarValue>>, usize)>,
    pub(super) limit_seen: usize,
    pub(super) limit_emitted: usize,
    pub(super) soft_spill_budget: usize,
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
        if params.len() != program.param_types.len() {
            return Err(SagaxError::ParamMismatch {
                slot: 0,
                reason: format!(
                    "expected {} parameters, got {}",
                    program.param_types.len(),
                    params.len()
                ),
            });
        }
        let mut owned_params = Vec::with_capacity(params.len());
        for (i, (p, expected)) in params.iter().zip(program.param_types.iter()).enumerate() {
            if !p.matches_type(expected) {
                return Err(SagaxError::ParamMismatch {
                    slot: i as u16,
                    reason: format!("expected {expected:?}"),
                });
            }
            owned_params.push(p.to_owned());
        }

        let buffers = vec![Vec::new(); program.num_buffers as usize];
        let join_tables = (0..program.num_join_tables).map(|_| None).collect();
        let nest_states = (0..program.num_nest_states).map(|_| None).collect();
        let set_states = (0..program.num_set_states)
            .map(|_| Some(SetOpState::new()))
            .collect();
        let rf_states = (0..program.num_rf_states)
            .map(|_| Some(RankFusionState::new()))
            .collect();

        Ok(Self {
            state: PipelineState::new(program.num_ops, knobs, native),
            program,
            params: owned_params,
            dialect,
            layouts,
            fallback,
            ledger,
            spill,
            simd,
            buffers,
            join_tables,
            nest_states,
            set_states,
            rf_states,
            active_sink: None,
            wait: PipeStageWait::Idle,
            source_eof: false,
            page_cursor: 0,
            pending_chunks: VecDeque::new(),
            limit_seen: 0,
            limit_emitted: 0,
            soft_spill_budget,
        })
    }

    /// Swap native kernel hooks at a step boundary (for mid-query tier switching).
    pub fn set_native_hooks(&mut self, hooks: NativeHooks) {
        self.state.set_native_hooks(hooks);
    }

    /// Borrow accumulated execution counters.
    pub fn stats(&self) -> &RunStats {
        &self.state.stats
    }

    /// Run one bounded step of the query, returning the next [`Step`] for the host to fulfil.
    pub fn resume(
        &mut self,
        mut input: Option<ResumeInput<'_>>,
        budget_rows: usize,
        sink: &mut dyn RowSink,
    ) -> Result<Step> {
        let mut budget_left = budget_rows.max(1);
        loop {
            if self.state.pipeline_idx >= self.program.pipelines.len() {
                return Ok(Step::Done);
            }

            // 1. Resume any pending drain or async continuation first.
            match core::mem::replace(&mut self.wait, PipeStageWait::Idle) {
                PipeStageWait::DrainingEmit {
                    pending_rows,
                    mut offset,
                } => {
                    while offset < pending_rows.len() {
                        if budget_left == 0 {
                            self.wait = PipeStageWait::DrainingEmit {
                                pending_rows,
                                offset,
                            };
                            return Ok(Step::Yield);
                        }
                        let status = sink.emit_row(&pending_rows[offset])?;
                        offset += 1;
                        budget_left -= 1;
                        self.state.stats.total_rows_out += 1;
                        if status == SinkStatus::Full {
                            self.wait = PipeStageWait::DrainingEmit {
                                pending_rows,
                                offset,
                            };
                            return Ok(Step::Yield);
                        }
                    }
                    if self.pending_chunks.is_empty() && self.source_eof {
                        self.finish_current_pipeline()?;
                        continue;
                    }
                }
                PipeStageWait::DrainingBufferEmit { buf_id, mut offset } => {
                    let buf_len = self.buffers[buf_id as usize].len();
                    while offset < buf_len {
                        if budget_left == 0 {
                            self.wait = PipeStageWait::DrainingBufferEmit { buf_id, offset };
                            return Ok(Step::Yield);
                        }
                        let row = &self.buffers[buf_id as usize][offset];
                        let status = sink.emit_row(row)?;
                        offset += 1;
                        budget_left -= 1;
                        self.state.stats.total_rows_out += 1;
                        if status == SinkStatus::Full {
                            self.wait = PipeStageWait::DrainingBufferEmit { buf_id, offset };
                            return Ok(Step::Yield);
                        }
                    }
                    self.finish_current_pipeline()?;
                    continue;
                }
                PipeStageWait::WaitingKeysLookup {
                    left_rows,
                    left_key_col,
                    kind,
                    stage_idx,
                } => {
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
                    let right_width = self.stage_lookup_right_width(stage_idx);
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
                    let op_idx = self.stage_op_index(stage_idx);
                    self.state.record_probe(op_idx, hits, misses);
                    if let Some(step) =
                        self.continue_stages_from(stage_idx + 1, out_rows, &mut budget_left, sink)?
                    {
                        return Ok(step);
                    }
                    if self.pending_chunks.is_empty() {
                        if self.source_eof {
                            self.finish_current_pipeline()?;
                        }
                        continue;
                    }
                }
                PipeStageWait::WaitingHostStep {
                    base_rows,
                    stage_idx,
                } => {
                    let Some(ResumeInput::HostColumns(extra)) = input.take() else {
                        return Err(SagaxError::Protocol(
                            "expected ResumeInput::HostColumns after Step::Host".to_owned(),
                        ));
                    };
                    if extra.len() != base_rows.len() {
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
                    if let Some(step) =
                        self.continue_stages_from(stage_idx + 1, combined, &mut budget_left, sink)?
                    {
                        return Ok(step);
                    }
                    if self.pending_chunks.is_empty() {
                        if self.source_eof {
                            self.finish_current_pipeline()?;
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
                    match self.process_source_input(inp, cursor, &mut budget_left, sink)? {
                        Some(step) => return Ok(step),
                        None => {
                            if self.source_eof && self.pending_chunks.is_empty() {
                                self.finish_current_pipeline()?;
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
                        self.continue_stages_from(start_stage, rows, &mut budget_left, sink)?
                    {
                        return Ok(step);
                    }
                }
                if self.source_eof {
                    self.finish_current_pipeline()?;
                    continue;
                }
            }

            // 2. Initialize pipeline sink state if starting a fresh pipeline.
            self.ensure_sink_initialized()?;

            // 3. Check pipeline source to emit next NeedPage or consume BlockingBuffer.
            let source_clone = self.program.pipelines[self.state.pipeline_idx]
                .source
                .clone();
            match source_clone {
                PipelineSource::BlockingBuffer { buf_id, .. } => {
                    let pipe = &self.program.pipelines[self.state.pipeline_idx];
                    if pipe.stages.is_empty() && matches!(pipe.sink, PipelineSink::Emit { .. }) {
                        self.wait = PipeStageWait::DrainingBufferEmit { buf_id, offset: 0 };
                        continue;
                    }
                    let rows = core::mem::take(&mut self.buffers[buf_id as usize]);
                    self.source_eof = true;
                    if let Some(step) =
                        self.continue_stages_from(0, rows, &mut budget_left, sink)?
                    {
                        return Ok(step);
                    }
                    self.finish_current_pipeline()?;
                }
                PipelineSource::KeyLookup {
                    collection,
                    key_param,
                    projection,
                    ..
                } => {
                    if let Some(inp) = input.take() {
                        match self.process_source_input(inp, 0, &mut budget_left, sink)? {
                            Some(step) => return Ok(step),
                            None => {
                                self.finish_current_pipeline()?;
                                continue;
                            }
                        }
                    }
                    let keys = match &self.params[key_param as usize] {
                        ScalarValue::List(items) => items.clone(),
                        single => vec![single.clone()],
                    };
                    self.wait = PipeStageWait::WaitingPage { cursor: 0 };
                    self.state.stats.steps_requested += 1;
                    return Ok(Step::NeedKeys(KeysRequest {
                        collection,
                        keys,
                        projection,
                    }));
                }
                PipelineSource::Scan {
                    collection,
                    projection,
                    reverse,
                    ..
                } => {
                    if let Some(inp) = input.take() {
                        match self.process_source_input(inp, 0, &mut budget_left, sink)? {
                            Some(step) => return Ok(step),
                            None => {
                                if self.source_eof {
                                    self.finish_current_pipeline()?;
                                }
                                continue;
                            }
                        }
                    }
                    let cursor = self.page_cursor;
                    self.page_cursor += 1;
                    let req = PageRequest {
                        pipeline_idx: self.state.pipeline_idx,
                        collection: Some(collection),
                        index: None,
                        source_id: None,
                        projection,
                        range: ScanRange {
                            reverse,
                            ..ScanRange::default()
                        },
                        cursor,
                    };
                    self.wait = PipeStageWait::WaitingPage { cursor };
                    self.state.stats.steps_requested += 1;
                    return Ok(Step::NeedPage(req));
                }
                PipelineSource::IndexScan {
                    collection,
                    index,
                    key_fields,
                    reverse,
                    bound_params,
                    ..
                } => {
                    if let Some(inp) = input.take() {
                        match self.process_source_input(inp, 0, &mut budget_left, sink)? {
                            Some(step) => return Ok(step),
                            None => {
                                if self.source_eof {
                                    self.finish_current_pipeline()?;
                                }
                                continue;
                            }
                        }
                    }
                    let mut range = ScanRange {
                        reverse,
                        ..ScanRange::default()
                    };
                    if let Some((lo_p, hi_p)) = bound_params {
                        if let ScalarValue::Bytes(b) = &self.params[lo_p as usize] {
                            range.lower = sagax_core::ScanBound::Included(b.clone());
                        }
                        if let ScalarValue::Bytes(b) = &self.params[hi_p as usize] {
                            range.upper = sagax_core::ScanBound::Included(b.clone());
                        }
                    }
                    let cursor = self.page_cursor;
                    self.page_cursor += 1;
                    let req = PageRequest {
                        pipeline_idx: self.state.pipeline_idx,
                        collection: Some(collection),
                        index: Some(index),
                        source_id: None,
                        projection: key_fields,
                        range,
                        cursor,
                    };
                    self.wait = PipeStageWait::WaitingPage { cursor };
                    self.state.stats.steps_requested += 1;
                    return Ok(Step::NeedPage(req));
                }
                PipelineSource::HostSource { source_id, .. } => {
                    if let Some(inp) = input.take() {
                        match self.process_source_input(inp, 0, &mut budget_left, sink)? {
                            Some(step) => return Ok(step),
                            None => {
                                if self.source_eof {
                                    self.finish_current_pipeline()?;
                                }
                                continue;
                            }
                        }
                    }
                    let cursor = self.page_cursor;
                    self.page_cursor += 1;
                    let req = PageRequest {
                        pipeline_idx: self.state.pipeline_idx,
                        collection: None,
                        index: None,
                        source_id: Some(source_id),
                        projection: Vec::new(),
                        range: ScanRange::default(),
                        cursor,
                    };
                    self.wait = PipeStageWait::WaitingPage { cursor };
                    self.state.stats.steps_requested += 1;
                    return Ok(Step::NeedPage(req));
                }
                PipelineSource::KeptInput { .. } => {
                    if let Some(inp) = input.take() {
                        match self.process_source_input(inp, 0, &mut budget_left, sink)? {
                            Some(step) => return Ok(step),
                            None => {
                                if self.source_eof {
                                    self.finish_current_pipeline()?;
                                }
                                continue;
                            }
                        }
                    }
                    let cursor = self.page_cursor;
                    self.page_cursor += 1;
                    let req = PageRequest {
                        pipeline_idx: self.state.pipeline_idx,
                        collection: None,
                        index: None,
                        source_id: None,
                        projection: Vec::new(),
                        range: ScanRange::default(),
                        cursor,
                    };
                    self.wait = PipeStageWait::WaitingPage { cursor };
                    self.state.stats.steps_requested += 1;
                    return Ok(Step::NeedPage(req));
                }
            }
        }
    }
}
