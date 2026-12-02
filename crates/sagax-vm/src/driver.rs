//! Resumable effect-protocol driver (`resume` -> `Step` -> host fulfilment).
//!
//! A call to [`PipelineDriver::resume`] runs synchronously over at most one page/batch
//! and one row budget, drops any transient state before returning, and never awaits,
//! locks, or performs I/O itself.

use std::sync::Arc;

use rapidhash::RapidHashMap;
use sagax_core::{
    CollectionId, DataType, Dialect, FieldId, HostStepId, IndexId, Ledger, NullOrder, ParamValue,
    Result, RunStats, SagaxError, ScalarValue, ScanRange, SortDir, SourceId, SpillStore,
};
use sagax_data::{
    ChunkArena, ColumnBatch, DataChunk, FallbackDecoder, LayoutDecoder, LayoutId, LayoutRegistry,
    RowPage, SelectionVector,
};
use sagax_plan::{JoinKind, SinkMode, UnnestMode};
use sagax_simd::SimdTable;

use crate::blocking::{
    BoundedTopK, DistinctState, ExternalHashGroupBy, ExternalSort, HashJoinTable, HashableKey,
    NestJoinState, RankFusionState, SetOpState, encode_composite_sort_key,
};
use crate::bytecode::{BytecodeProgram, PipelineSink, PipelineSource, StageOp};
use crate::interpreter::{eval_expr_chunk, eval_expr_into_arena, eval_filter_stage};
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

enum PipeStageWait {
    Idle,
    WaitingPage { cursor: u64 },
    WaitingKeysLookup { left_rows: Vec<Vec<ScalarValue>>, left_key_col: u16, kind: JoinKind, stage_idx: usize, remaining_stages: bool },
    WaitingHostStep { base_rows: Vec<Vec<ScalarValue>>, stage_idx: usize },
    DrainingEmit { pending_rows: Vec<Vec<ScalarValue>>, offset: usize },
    DrainingBufferEmit { buf_id: u16, offset: usize },
}

enum BlockingSinkState {
    Sort(ExternalSort, Vec<(SortDir, NullOrder)>),
    TopK(BoundedTopK, Vec<(SortDir, NullOrder)>),
    Aggregate(ExternalHashGroupBy),
    HashBuild(HashJoinTable),
    NestChild(NestJoinState, bool, Option<usize>),
    Distinct(DistinctState),
}

/// Resumable pipeline state machine executing a [`BytecodeProgram`] over pages and budgets.
pub struct PipelineDriver {
    program: Arc<BytecodeProgram>,
    params: Vec<ScalarValue>,
    state: PipelineState,
    dialect: Arc<dyn Dialect>,
    layouts: Arc<LayoutRegistry>,
    fallback: Option<Arc<dyn FallbackDecoder>>,
    ledger: Arc<dyn Ledger>,
    spill: Arc<dyn SpillStore>,
    simd: SimdTable,
    buffers: Vec<Vec<Vec<ScalarValue>>>,
    join_tables: Vec<Option<HashJoinTable>>,
    nest_states: Vec<Option<NestJoinState>>,
    set_states: Vec<Option<SetOpState>>,
    rf_states: Vec<Option<RankFusionState>>,
    active_sink: Option<BlockingSinkState>,
    wait: PipeStageWait,
    source_eof: bool,
    limit_seen: usize,
    limit_emitted: usize,
    soft_spill_budget: usize,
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
                    if self.source_eof {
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
                    ..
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
                            (JoinKind::Inner, Some(rrows)) => {
                                hits += 1;
                                for rr in rrows {
                                    let mut combined = lrow.clone();
                                    combined.extend(rr.iter().cloned());
                                    out_rows.push(combined);
                                }
                            }
                            (JoinKind::Inner, None) => misses += 1,
                            (JoinKind::Left, Some(rrows)) => {
                                hits += 1;
                                for rr in rrows {
                                    let mut combined = lrow.clone();
                                    combined.extend(rr.iter().cloned());
                                    out_rows.push(combined);
                                }
                            }
                            (JoinKind::Left, None) => {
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
                    if let Some(step) = self.continue_stages_from(
                        stage_idx + 1,
                        out_rows,
                        &mut budget_left,
                        sink,
                    )? {
                        return Ok(step);
                    }
                    if self.source_eof {
                        self.finish_current_pipeline()?;
                    }
                    continue;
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
                    if let Some(step) = self.continue_stages_from(
                        stage_idx + 1,
                        combined,
                        &mut budget_left,
                        sink,
                    )? {
                        return Ok(step);
                    }
                    if self.source_eof {
                        self.finish_current_pipeline()?;
                    }
                    continue;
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
                            if self.source_eof {
                                self.finish_current_pipeline()?;
                            }
                            continue;
                        }
                    }
                }
                PipeStageWait::Idle => {}
            }

            // 2. Initialize pipeline sink state if starting a fresh pipeline.
            self.ensure_sink_initialized()?;

            // 3. Check pipeline source to emit next NeedPage or consume BlockingBuffer.
            let source_clone = self.program.pipelines[self.state.pipeline_idx].source.clone();
            match source_clone {
                PipelineSource::BlockingBuffer { buf_id, .. } => {
                    let pipe = &self.program.pipelines[self.state.pipeline_idx];
                    if pipe.stages.is_empty() && matches!(pipe.sink, PipelineSink::Emit { .. }) {
                        self.wait = PipeStageWait::DrainingBufferEmit { buf_id, offset: 0 };
                        continue;
                    }
                    let rows = core::mem::take(&mut self.buffers[buf_id as usize]);
                    self.source_eof = true;
                    if let Some(step) = self.continue_stages_from(0, rows, &mut budget_left, sink)? {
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
                        cursor: 0,
                    };
                    self.wait = PipeStageWait::WaitingPage { cursor: 0 };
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
                    let req = PageRequest {
                        pipeline_idx: self.state.pipeline_idx,
                        collection: Some(collection),
                        index: Some(index),
                        source_id: None,
                        projection: key_fields,
                        range,
                        cursor: 0,
                    };
                    self.wait = PipeStageWait::WaitingPage { cursor: 0 };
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
                    let req = PageRequest {
                        pipeline_idx: self.state.pipeline_idx,
                        collection: None,
                        index: None,
                        source_id: Some(source_id),
                        projection: Vec::new(),
                        range: ScanRange::default(),
                        cursor: 0,
                    };
                    self.wait = PipeStageWait::WaitingPage { cursor: 0 };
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
                    let req = PageRequest {
                        pipeline_idx: self.state.pipeline_idx,
                        collection: None,
                        index: None,
                        source_id: None,
                        projection: Vec::new(),
                        range: ScanRange::default(),
                        cursor: 0,
                    };
                    self.wait = PipeStageWait::WaitingPage { cursor: 0 };
                    self.state.stats.steps_requested += 1;
                    return Ok(Step::NeedPage(req));
                }
            }
        }
    }

    fn ensure_sink_initialized(&mut self) -> Result<()> {
        if self.active_sink.is_some() {
            return Ok(());
        }
        let sink = self.program.pipelines[self.state.pipeline_idx].sink.clone();
        self.active_sink = match sink {
            PipelineSink::Sort { keys, .. } => {
                let specs: Vec<(SortDir, NullOrder)> =
                    keys.iter().map(|k| (k.dir, k.nulls)).collect();
                Some(BlockingSinkState::Sort(
                    ExternalSort::new(
                        Arc::clone(&self.ledger),
                        Arc::clone(&self.spill),
                        self.soft_spill_budget,
                    ),
                    specs,
                ))
            }
            PipelineSink::TopK {
                keys,
                limit_param,
                offset_param,
                ..
            } => {
                let limit = match self.params[limit_param as usize] {
                    ScalarValue::Int64(v) => v.max(0) as usize,
                    _ => return Err(SagaxError::Execution("TopK limit must be Int64".to_owned())),
                };
                let offset = match self.params[offset_param as usize] {
                    ScalarValue::Int64(v) => v.max(0) as usize,
                    _ => {
                        return Err(SagaxError::Execution(
                            "TopK offset must be Int64".to_owned(),
                        ));
                    }
                };
                let specs: Vec<(SortDir, NullOrder)> =
                    keys.iter().map(|k| (k.dir, k.nulls)).collect();
                Some(BlockingSinkState::TopK(
                    BoundedTopK::new(limit, offset),
                    specs,
                ))
            }
            PipelineSink::Aggregate {
                group_by,
                aggs,
                keep_group_members,
                ..
            } => {
                let kinds = aggs.iter().map(|a| a.kind).collect();
                Some(BlockingSinkState::Aggregate(ExternalHashGroupBy::new(
                    kinds,
                    keep_group_members,
                    group_by.is_empty(),
                    Arc::clone(&self.ledger),
                    Arc::clone(&self.spill),
                    self.soft_spill_budget,
                )))
            }
            PipelineSink::HashJoinBuild { .. } => {
                let width = self.program.pipelines[self.state.pipeline_idx]
                    .output_schema
                    .len();
                Some(BlockingSinkState::HashBuild(HashJoinTable::new(
                    Arc::clone(&self.ledger),
                    width,
                )))
            }
            PipelineSink::NestJoinChild {
                child_sort,
                child_limit_param,
                ..
            } => {
                let limit = child_limit_param
                    .map(|p| match self.params[p as usize] {
                        ScalarValue::Int64(v) if v >= 0 => Ok(v as usize),
                        _ => Err(SagaxError::Execution(
                            "NestJoin child limit must be non-negative Int64".to_owned(),
                        )),
                    })
                    .transpose()?;
                Some(BlockingSinkState::NestChild(
                    NestJoinState::new(),
                    !child_sort.is_empty(),
                    limit,
                ))
            }
            PipelineSink::Distinct { key_cols, .. } => {
                Some(BlockingSinkState::Distinct(DistinctState::new(key_cols)))
            }
            PipelineSink::Emit { .. }
            | PipelineSink::NestJoinParent { .. }
            | PipelineSink::SetOpSide { .. }
            | PipelineSink::RankFusionSide { .. } => None,
        };
        Ok(())
    }

    fn finish_current_pipeline(&mut self) -> Result<()> {
        let sink = self.program.pipelines[self.state.pipeline_idx].sink.clone();
        let active = self.active_sink.take();
        match (sink, active) {
            (PipelineSink::Sort { buf_id, .. }, Some(BlockingSinkState::Sort(sorter, _))) => {
                self.buffers[buf_id as usize] = sorter.finish()?;
            }
            (PipelineSink::TopK { buf_id, .. }, Some(BlockingSinkState::TopK(topk, _))) => {
                self.buffers[buf_id as usize] = topk.finish();
            }
            (
                PipelineSink::Aggregate { buf_id, .. },
                Some(BlockingSinkState::Aggregate(agg)),
            ) => {
                self.buffers[buf_id as usize] = agg.finish(&*self.dialect)?;
            }
            (
                PipelineSink::HashJoinBuild { table_id, .. },
                Some(BlockingSinkState::HashBuild(mut tbl)),
            ) => {
                tbl.seal();
                self.join_tables[table_id as usize] = Some(tbl);
            }
            (
                PipelineSink::NestJoinChild { nest_id, .. },
                Some(BlockingSinkState::NestChild(mut state, has_sort, limit)),
            ) => {
                state.seal(has_sort, limit);
                self.nest_states[nest_id as usize] = Some(state);
            }
            (PipelineSink::Distinct { buf_id, .. }, Some(BlockingSinkState::Distinct(dist))) => {
                self.buffers[buf_id as usize] = dist.finish();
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
                    self.buffers[buf_id as usize] = st.finish(kind);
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
                    ScalarValue::Int64(v) => v,
                    _ => 60,
                };
                if let Some(rf) = self.rf_states[rf_id as usize].take() {
                    self.buffers[buf_id as usize] = rf.finish(id_col, score_col, k);
                }
            }
            _ => {}
        }
        self.state.pipeline_idx += 1;
        self.source_eof = false;
        self.limit_seen = 0;
        self.limit_emitted = 0;
        self.wait = PipeStageWait::Idle;
        Ok(())
    }

    fn process_source_input(
        &mut self,
        input: ResumeInput<'_>,
        _cursor: u64,
        budget_left: &mut usize,
        sink: &mut dyn RowSink,
    ) -> Result<Option<Step>> {
        let pipe = &self.program.pipelines[self.state.pipeline_idx];
        let cap = self.state.knobs.chunk_cap.max(1);
        match input {
            ResumeInput::Page(page) => {
                if page.entries.is_empty() {
                    self.source_eof = true;
                    return Ok(None);
                }
                self.state.stats.total_rows_in += page.entries.len() as u64;
                // Process in cache-sized chunks up to `cap`.
                let mut start = 0usize;
                while start < page.entries.len() {
                    let end = (start + cap).min(page.entries.len());
                    let slice = &page.entries[start..end];
                    start = end;

                    let (chunk, next_stage_idx) = self.decode_row_chunk(&pipe.source, slice)?;
                    if let Some(step) =
                        self.run_chunk_through_stages(chunk, next_stage_idx, budget_left, sink)?
                    {
                        return Ok(Some(step));
                    }
                }
                Ok(None)
            }
            ResumeInput::Batch(batch) => {
                if batch.len == 0 {
                    self.source_eof = true;
                    return Ok(None);
                }
                self.state.stats.total_rows_in += batch.len as u64;
                let (projection, schema) = match &pipe.source {
                    PipelineSource::Scan {
                        projection, schema, ..
                    } => (projection.clone(), schema.clone()),
                    PipelineSource::IndexScan {
                        key_fields, schema, ..
                    } => (key_fields.clone(), schema.clone()),
                    PipelineSource::KeyLookup {
                        projection, schema, ..
                    } => (projection.clone(), schema.clone()),
                    _ => {
                        return Err(SagaxError::Protocol(
                            "ColumnBatch provided for non-columnar source".to_owned(),
                        ));
                    }
                };
                let mut start = 0usize;
                while start < batch.len {
                    let end = (start + cap).min(batch.len);
                    let mut chunk = DataChunk::with_schema(&schema, end - start);
                    unsafe { batch.load_chunk_range(&projection, start, end, false, &mut chunk)? };
                    start = end;
                    if let Some(step) = self.run_chunk_through_stages(chunk, 0, budget_left, sink)? {
                        return Ok(Some(step));
                    }
                }
                Ok(None)
            }
            ResumeInput::DecodedRows { rows, eof } => {
                self.source_eof = eof;
                self.state.stats.total_rows_in += rows.len() as u64;
                let schema = pipe.source.schema().to_vec();
                let mut start = 0usize;
                while start < rows.len() {
                    let end = (start + cap).min(rows.len());
                    let chunk = rows_to_chunk(&rows[start..end], &schema)?;
                    start = end;
                    if let Some(step) = self.run_chunk_through_stages(chunk, 0, budget_left, sink)? {
                        return Ok(Some(step));
                    }
                }
                Ok(None)
            }
            ResumeInput::Keys(pairs) => {
                self.source_eof = true;
                let rows: Vec<Vec<ScalarValue>> = pairs.into_iter().map(|(_, r)| r).collect();
                self.state.stats.total_rows_in += rows.len() as u64;
                let schema = pipe.source.schema().to_vec();
                let chunk = rows_to_chunk(&rows, &schema)?;
                self.run_chunk_through_stages(chunk, 0, budget_left, sink)
            }
            ResumeInput::HostColumns(_) => Err(SagaxError::Protocol(
                "unexpected HostColumns for source input".to_owned(),
            )),
        }
    }

    fn decode_row_chunk(
        &mut self,
        source: &PipelineSource,
        entries: &[sagax_data::RowEntry<'_>],
    ) -> Result<(DataChunk, usize)> {
        let pipe = &self.program.pipelines[self.state.pipeline_idx];
        match source {
            PipelineSource::Scan {
                collection,
                projection,
                schema,
                pred_cols,
                out_cols,
                include_meta,
                ..
            } => {
                let layout_id = LayoutId::CollectionValue(*collection);
                let spec = self.layouts.get(layout_id).ok_or_else(|| {
                    SagaxError::Layout(format!("no layout registered for {:?}", layout_id))
                })?;
                let mut chunk = DataChunk::with_schema(schema, entries.len());
                chunk.row_count = entries.len();
                chunk.selection.reset_flat(entries.len());
                let fb = self.fallback.as_deref();

                // Staged decode: decode predicate fields first if there is a leading Filter and un-needed output fields!
                if !out_cols.is_empty() && matches!(pipe.stages.first(), Some(StageOp::Filter { .. }))
                {
                    let pred_fids: Vec<FieldId> = pred_cols
                        .iter()
                        .filter_map(|&c| projection.get(c as usize).copied())
                        .collect();
                    let mut pred_vecs: Vec<_> = pred_fids
                        .iter()
                        .map(|fid| {
                            let pos = projection.iter().position(|p| p == fid).unwrap_or(0);
                            sagax_data::ColumnVector::with_capacity(
                                schema[pos].clone(),
                                entries.len(),
                            )
                        })
                        .collect();
                    LayoutDecoder::decode_stage(
                        spec,
                        entries,
                        &pred_fids,
                        None,
                        &mut pred_vecs,
                        &mut chunk.arena,
                        fb,
                    )?;
                    for (&col_idx, vec) in pred_cols.iter().zip(pred_vecs) {
                        chunk.columns[col_idx as usize] = vec;
                    }
                    let StageOp::Filter {
                        op_index,
                        predicates,
                    } = &pipe.stages[0]
                    else {
                        unreachable!();
                    };
                    eval_filter_stage(
                        *op_index,
                        predicates,
                        &mut chunk,
                        &self.params,
                        &*self.dialect,
                        &self.simd,
                        &mut self.state,
                    )?;

                    // Stage 2: decode remaining output fields ONLY for surviving rows!
                    let out_fids: Vec<FieldId> = out_cols
                        .iter()
                        .filter_map(|&c| projection.get(c as usize).copied())
                        .collect();
                    let mut out_vecs: Vec<_> = out_fids
                        .iter()
                        .map(|fid| {
                            let pos = projection.iter().position(|p| p == fid).unwrap_or(0);
                            sagax_data::ColumnVector::with_capacity(
                                schema[pos].clone(),
                                chunk.selection.len(),
                            )
                        })
                        .collect();
                    LayoutDecoder::decode_stage(
                        spec,
                        entries,
                        &out_fids,
                        Some(&chunk.selection),
                        &mut out_vecs,
                        &mut chunk.arena,
                        fb,
                    )?;
                    // Align surviving decoded columns into full row-indexed chunk slots.
                    for (&col_idx, dense_vec) in out_cols.iter().zip(out_vecs) {
                        let mut full = sagax_data::ColumnVector::with_capacity(
                            schema[col_idx as usize].clone(),
                            entries.len(),
                        );
                        let mut sel_pos = 0usize;
                        for r in 0..entries.len() {
                            if sel_pos < chunk.selection.len()
                                && chunk.selection.get(sel_pos) as usize == r
                            {
                                let sv = unsafe { dense_vec.get_scalar(sel_pos) };
                                full.push_scalar(&sv, &mut chunk.arena)?;
                                sel_pos += 1;
                            } else {
                                full.push_null();
                            }
                        }
                        chunk.columns[col_idx as usize] = full;
                    }
                    if *include_meta {
                        fill_meta_cols(&mut chunk, projection.len(), entries)?;
                    }
                    return Ok((chunk, 1));
                }

                // Single-stage decode when all columns are predicate columns or no Filter leads.
                let mut doc_vecs = sagax_data::layout::allocate_vectors_for_fields(
                    spec,
                    projection,
                    entries.len(),
                )?;
                LayoutDecoder::decode_stage(
                    spec,
                    entries,
                    projection,
                    None,
                    &mut doc_vecs,
                    &mut chunk.arena,
                    fb,
                )?;
                for (i, vec) in doc_vecs.into_iter().enumerate() {
                    chunk.columns[i] = vec;
                }
                if *include_meta {
                    fill_meta_cols(&mut chunk, projection.len(), entries)?;
                }
                Ok((chunk, 0))
            }
            PipelineSource::IndexScan {
                index,
                key_fields,
                schema,
                ..
            } => {
                let layout_id = LayoutId::IndexKey(*index);
                let spec = self.layouts.get(layout_id).ok_or_else(|| {
                    SagaxError::Layout(format!("no layout registered for {:?}", layout_id))
                })?;
                let mut chunk = DataChunk::with_schema(schema, entries.len());
                chunk.row_count = entries.len();
                chunk.selection.reset_flat(entries.len());
                LayoutDecoder::decode_stage(
                    spec,
                    entries,
                    key_fields,
                    None,
                    &mut chunk.columns,
                    &mut chunk.arena,
                    self.fallback.as_deref(),
                )?;
                Ok((chunk, 0))
            }
            _ => Err(SagaxError::Protocol(
                "RowPage provided for non-row-layout source".to_owned(),
            )),
        }
    }

    fn run_chunk_through_stages(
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
                    let out_schema: Vec<DataType> =
                        exprs.iter().map(|e| e.result_type.clone()).collect();
                    let mut next = DataChunk::with_schema(&out_schema, chunk.row_count);
                    next.row_count = chunk.row_count;
                    next.selection = chunk.selection.clone();
                    for (ci, expr) in exprs.iter().enumerate() {
                        next.columns[ci] = eval_expr_into_arena(
                            expr,
                            &chunk,
                            &self.params,
                            &*self.dialect,
                            &self.simd,
                            &mut next.arena,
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
                        remaining_stages: idx + 1 < stage_len,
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
                    let mut eval_keys = Vec::with_capacity(left_keys.len());
                    for lk in &left_keys {
                        eval_keys.push(eval_expr_chunk(
                            lk,
                            &chunk,
                            &self.params,
                            &*self.dialect,
                            &self.simd,
                        )?);
                    }
                    let lrows = chunk_to_rows(&chunk);
                    let mut combined_schema: Vec<DataType> =
                        chunk.columns.iter().map(|c| c.data_type.clone()).collect();
                    if matches!(kind, JoinKind::Inner | JoinKind::Left) {
                        combined_schema.extend(right_schema.iter().cloned());
                    }
                    let mut out_rows = Vec::new();
                    let mut hits = 0usize;
                    let mut misses = 0usize;
                    let table = self.join_tables[table_id as usize].as_ref().ok_or_else(|| {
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
                                let fv = eval_expr_chunk(
                                    on,
                                    &tmp_chunk,
                                    &self.params,
                                    &*self.dialect,
                                    &self.simd,
                                )?;
                                if !matches!(
                                    unsafe { fv.get_scalar(0) },
                                    ScalarValue::Bool(true)
                                ) {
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
                            JoinKind::Inner => out_rows.extend(matched),
                            JoinKind::Left => {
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

    fn continue_stages_from(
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

    fn schema_before_stage(&self, stage_idx: usize) -> Vec<DataType> {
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
                    if matches!(kind, JoinKind::Inner | JoinKind::Left) {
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

    fn feed_chunk_to_sink(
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
                let mut key_cols = Vec::with_capacity(keys.len());
                for k in &keys {
                    key_cols.push(eval_expr_chunk(
                        &k.expr,
                        chunk,
                        &self.params,
                        &*self.dialect,
                        &self.simd,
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
                let mut key_cols = Vec::with_capacity(keys.len());
                for k in &keys {
                    key_cols.push(eval_expr_chunk(
                        &k.expr,
                        chunk,
                        &self.params,
                        &*self.dialect,
                        &self.simd,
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
                let mut gcols = Vec::with_capacity(group_by.len());
                for g in &group_by {
                    gcols.push(eval_expr_chunk(
                        g,
                        chunk,
                        &self.params,
                        &*self.dialect,
                        &self.simd,
                    )?);
                }
                let mut acols = Vec::with_capacity(aggs.len());
                for agg in &aggs {
                    let expr_col = agg
                        .expr
                        .as_ref()
                        .map(|e| {
                            eval_expr_chunk(e, chunk, &self.params, &*self.dialect, &self.simd)
                        })
                        .transpose()?;
                    let filt_col = agg
                        .filter
                        .as_ref()
                        .map(|f| {
                            eval_expr_chunk(f, chunk, &self.params, &*self.dialect, &self.simd)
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
                let mut kcols = Vec::with_capacity(right_keys.len());
                for rk in &right_keys {
                    kcols.push(eval_expr_chunk(
                        rk,
                        chunk,
                        &self.params,
                        &*self.dialect,
                        &self.simd,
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
                let kcol = eval_expr_chunk(
                    &child_key,
                    chunk,
                    &self.params,
                    &*self.dialect,
                    &self.simd,
                )?;
                let mut scols = Vec::with_capacity(child_sort.len());
                for sk in &child_sort {
                    scols.push((
                        eval_expr_chunk(&sk.expr, chunk, &self.params, &*self.dialect, &self.simd)?,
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
                let pcol = eval_expr_chunk(
                    &parent_key,
                    chunk,
                    &self.params,
                    &*self.dialect,
                    &self.simd,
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
                    let list = ScalarValue::List(
                        children.into_iter().map(ScalarValue::List).collect(),
                    );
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
            PipelineSink::SetOpSide { set_id, is_left, .. } => {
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

    fn stage_lookup_right_width(&self, stage_idx: usize) -> usize {
        match &self.program.pipelines[self.state.pipeline_idx].stages[stage_idx] {
            StageOp::LookupJoin { right_schema, .. } => right_schema.len(),
            _ => 0,
        }
    }

    fn stage_op_index(&self, stage_idx: usize) -> u16 {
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

fn fill_meta_cols(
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
        chunk.columns[base_col].push_scalar(&ScalarValue::Bytes(doc_id.to_vec()), &mut chunk.arena)?;
    }
    Ok(())
}

fn rows_to_chunk(rows: &[Vec<ScalarValue>], schema: &[DataType]) -> Result<DataChunk> {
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

fn chunk_to_rows(chunk: &DataChunk) -> Vec<Vec<ScalarValue>> {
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
