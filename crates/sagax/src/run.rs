//! The running state machine of one query: [`QueryRun`], and the optional shadow check of a native
//! run against the interpreter.

use core::sync::atomic::Ordering;
use std::sync::Arc;

use sagax_cache::PlanRecord;
use sagax_core::{DataType, ParamValue, Result, RunStats, SagaxError, SampleCounts, ScalarValue};
use sagax_data::native::NativePlan;
use sagax_data::{RowEntry, RowPage};
use sagax_jit::LoadMode;
use sagax_vm::state::NativeHooks;
use sagax_vm::{
    AccessGateMode, MemoryRowSink, PipelineDriver, ResumeInput, RowSink, SinkStatus, Step,
};

use crate::engine::{CompilePolicy, EngineInner, Workspace, load_kernel, run_env_of};

#[derive(Clone)]
pub(crate) struct OwnedShadowEntry {
    pub(crate) key: Vec<u8>,
    pub(crate) value: Vec<u8>,
    pub(crate) doc_id: Option<Vec<u8>>,
    pub(crate) deleted: bool,
    pub(crate) version: u64,
}

#[derive(Clone)]
pub(crate) enum OwnedShadowInput {
    Page {
        page_id: u64,
        entries: Vec<OwnedShadowEntry>,
    },
    MaskedPage {
        page_id: u64,
        entries: Vec<OwnedShadowEntry>,
        mask: Vec<u64>,
    },
    DecodedRows {
        rows: Vec<Vec<ScalarValue>>,
        eof: bool,
    },
    Keys(Vec<(ScalarValue, Vec<ScalarValue>)>),
    HostColumns(Vec<Vec<ScalarValue>>),
    AccessMask(Vec<u64>),
    /// The page or batch of the previous call, passed again: replay passes the same owned page.
    Same,
}

pub(crate) struct ShadowRecorder {
    pub(crate) params: Vec<ScalarValue>,
    pub(crate) inputs: Vec<(Option<OwnedShadowInput>, usize)>,
    pub(crate) native_rows: Vec<Vec<ScalarValue>>,
    /// Whether the last step asked for new input, so a page or batch now is a new one.
    pub(crate) expect_new: bool,
    /// Identity of the page or batch last recorded, so only that very input counts as the same.
    pub(crate) last_id: Option<InputIdent>,
}

/// Where a page or batch lives and how long it is: kind, address, length and a page id or column
/// count. Compared, never dereferenced.
pub(crate) type InputIdent = (u8, usize, usize, u64);

fn input_ident(inp: &ResumeInput<'_>) -> Option<InputIdent> {
    match inp {
        ResumeInput::Page(p) | ResumeInput::MaskedPage { page: p, .. } => {
            Some((0, p.entries.as_ptr() as usize, p.entries.len(), p.page_id))
        }
        other => other.lent_batch().map(|(b, _)| {
            (
                1,
                b.columns.as_ptr() as usize,
                b.len,
                b.columns.len() as u64,
            )
        }),
    }
}

/// The record a run reads: lent by the plan handle (nothing cloned or counted), or owned by the
/// run for the one start that found the shared record while the handle held none it could lend.
pub(crate) enum RunRecord<'p> {
    Held(&'p Arc<PlanRecord>),
    Owned(Arc<PlanRecord>),
}

impl RunRecord<'_> {
    /// The record itself; resolved once per call that needs it, never per row.
    #[inline]
    pub(crate) fn get(&self) -> &PlanRecord {
        match self {
            Self::Held(r) => r,
            Self::Owned(r) => r,
        }
    }

    pub(crate) fn arc(&self) -> &Arc<PlanRecord> {
        match self {
            Self::Held(r) => r,
            Self::Owned(r) => r,
        }
    }
}

/// What the end of a run writes to its record and asks of the cache: the run's call and rows are
/// added to the record, and a record that has earned code, has code on disk no job has checked,
/// or whose interpreter time so far pays for a compile asks for it. `wide` says the run met a
/// chunk wide enough for one of the plan's native entries. A [`QueryRun`] and the single-document
/// fast path both end here, so they cannot disagree.
pub(crate) fn finish_run(
    engine: &EngineInner,
    record: &RunRecord<'_>,
    rows: u64,
    sample: SampleCounts,
    wide: bool,
) {
    let rec = record.get();
    rec.record_run(rows.max(1), sample, engine.cache.epoch());

    // The cheap exits come first: the estimate test of `Averages` does a wide division.
    if !rec.in_index.load(Ordering::Acquire) || rec.native_slot.load().is_some() {
        return;
    }
    let earned = rec.earned.load(Ordering::Relaxed);
    let disk_unchecked =
        rec.disk_unchecked.load(Ordering::Relaxed) && !rec.verify_requested.load(Ordering::Relaxed);
    let hot = !(earned || disk_unchecked)
        && wide
        && match engine.compile_policy {
            CompilePolicy::FirstRun => rec.has_native_plan(),
            CompilePolicy::Averages => engine.cache.earns_compile(rec),
        };
    if !(earned || disk_unchecked || hot) {
        return;
    }
    let queued = if rec.disk_loc.load().is_some() {
        let _ = engine.cache.request_verify_disk(record.arc());
        false
    } else if engine.cache.load_mode() != LoadMode::InterpreterOnly
        && !rec.compile_requested.load(Ordering::Acquire)
        && rec.has_native_plan()
    {
        engine.cache.request_compile(Arc::clone(record.arc()))
    } else {
        false
    };
    // The estimate test may have claimed the first compile of a class: one that was not queued
    // gives it back.
    if hot
        && !queued
        && let Some(plan) = rec.native_plan()
    {
        engine.cache.release_seeding(plan);
    }
}

/// Whether a one-row call meets a chunk wide enough for one of the plan's entries: the
/// single-document path has no chunk of its own, so it counts as a chunk of one row.
pub(crate) fn one_row_is_wide(plan: Option<&NativePlan>) -> bool {
    plan.is_some_and(|p| p.entries.iter().any(|s| s.min_rows <= 1))
}

struct ShadowSinkProxy<'a> {
    inner: &'a mut dyn RowSink,
    captured: &'a mut Vec<Vec<ScalarValue>>,
}

impl RowSink for ShadowSinkProxy<'_> {
    fn open_list(&mut self) -> Result<()> {
        self.inner.open_list()
    }

    fn emit_row(&mut self, row: &[ScalarValue]) -> Result<SinkStatus> {
        self.captured.push(row.to_vec());
        self.inner.emit_row(row)
    }

    fn close_list(&mut self) -> Result<()> {
        self.inner.close_list()
    }
}

/// Active query execution state machine driven by `resume`. It borrows the engine and the plan it
/// runs, and `'p` also bounds the arguments, so starting a run on a record the handle lends clones
/// no engine, program, dialect, layout, fallback or key-bound handle. A plan whose own record is
/// not the indexed one stores the indexed record on the first start that finds it, and runs borrow
/// that record from then on. A run owns its record, and one handle to each environment part, only
/// when the handle's settled record was trimmed or the start found another thread storing the
/// settled record.
pub struct QueryRun<'p> {
    pub(crate) engine: &'p EngineInner,
    pub(crate) record: RunRecord<'p>,
    pub(crate) driver: PipelineDriver<'p>,
    /// Generation of the native code the driver's hooks were filled from; `0` for none.
    pub(crate) generation: u64,
    pub(crate) shadow: Option<ShadowRecorder>,
    pub(crate) finished: bool,
}

impl QueryRun<'_> {
    /// Run one bounded step over `input`, writing output to `sink`. `budget_rows` counts rows
    /// admitted from the input or read back from a buffer, charged per chunk.
    ///
    /// The host passes the page or batch it was given again on every call until the run asks for
    /// the next one (see [`ResumeInput`]); a call that answers a keyed lookup or a host step
    /// passes the answer instead.
    ///
    /// Checks `record.native_slot` at every step boundary so running queries both upgrade
    /// to newly compiled native code and downgrade safely to Interpreter if disabled or evicted.
    pub fn resume(
        &mut self,
        input: Option<ResumeInput<'_>>,
        budget_rows: usize,
        sink: &mut dyn RowSink,
    ) -> Result<Step> {
        // Bidirectional tier switch check at step boundary. The slot is read under a guard held
        // for this call only, so reclamation waits for at most one page of work; the run keeps the
        // generation its stage table was filled from, never the kernel.
        let guard = self.record.get().native_slot.load();
        let generation = guard.as_ref().map_or(0, |k| k.generation);
        if generation != self.generation {
            match guard.as_ref() {
                Some(k) => {
                    // A refusal of the ledger leaves the run interpreted, and the generation is
                    // kept below so it does not retry at every resume.
                    if load_kernel(self.engine, &mut self.driver, k).is_err() {
                        self.driver.unload_native();
                        self.engine.cache.note_native_refusal();
                    }
                }
                None => self.driver.unload_native(),
            }
            self.generation = generation;
        }

        // A call of a run that holds a native entry is not counted.
        let interpreted = generation == 0;

        if let Some(rec) = &mut self.shadow {
            let ident = input.as_ref().and_then(input_ident);
            let owned_inp = input.as_ref().map(|inp| {
                if ident.is_some() && !rec.expect_new && ident == rec.last_id {
                    OwnedShadowInput::Same
                } else {
                    snapshot_resume_input(inp)
                }
            });
            if ident.is_some() {
                rec.last_id = ident;
            }
            rec.inputs.push((owned_inp, budget_rows));
        }

        let res = if let Some(rec) = &mut self.shadow {
            let mut proxy = ShadowSinkProxy {
                inner: sink,
                captured: &mut rec.native_rows,
            };
            self.driver
                .resume_counted(input, budget_rows, &mut proxy, interpreted)
        } else {
            self.driver
                .resume_counted(input, budget_rows, sink, interpreted)
        };
        drop(guard);

        if let Some(rec) = &mut self.shadow {
            rec.expect_new = matches!(
                res,
                Ok(Step::NeedPage(_)
                    | Step::NeedKeys(_)
                    | Step::Host(_)
                    | Step::NeedAccessMask(_))
            );
        }

        let step = match res {
            Ok(s) => s,
            Err(e) => {
                // A host contract error is not a native divergence, and the host may retry with
                // the right input, which the recorded inputs no longer replay: drop the sample.
                if matches!(e, SagaxError::Protocol(_)) {
                    self.shadow = None;
                } else if self.shadow.is_some() {
                    self.verify_shadow_result(true);
                }
                return Err(e);
            }
        };

        if matches!(step, Step::Done) && !self.finished {
            self.finished = true;
            if self.shadow.is_some() {
                self.verify_shadow_result(false);
            }
            let stats = self.driver.stats();
            let (rows, sample) = (stats.total_rows_in, stats.sample());
            let wide = self.driver.wide_chunk_seen();
            finish_run(self.engine, &self.record, rows, sample, wide);
        }
        Ok(step)
    }

    fn verify_shadow_result(&mut self, native_errored: bool) {
        let Some(rec) = self.shadow.take() else {
            return;
        };
        let borrowed: Vec<ParamValue<'_>> = rec.params.iter().map(scalar_to_param).collect();
        let Ok(mut shadow_drv) = PipelineDriver::with_env(
            run_env_of(self.engine, &self.record),
            &borrowed,
            self.engine.simd,
            self.engine.knobs,
            NativeHooks::default(),
            self.engine.soft_spill_budget,
            Box::default(),
        ) else {
            return;
        };
        shadow_drv.set_access_mode(self.driver.access_mode());

        let mut shadow_sink = MemoryRowSink::default();
        let mut shadow_errored = false;
        let mut idx = 0usize;
        let mut guard_steps = 0usize;
        // The page the replay holds: passed again on every call until the next one arrives.
        let mut held: Option<(u64, Vec<RowEntry<'_>>, Option<&[u64]>)> = None;
        while guard_steps < rec.inputs.len().saturating_add(16) {
            guard_steps += 1;
            let (next_inp, b) = match rec.inputs.get(idx) {
                Some((inp, b)) => (inp.as_ref(), *b),
                None => (None, usize::MAX),
            };
            idx += 1;
            let tail = idx > rec.inputs.len();
            let res = match next_inp {
                Some(OwnedShadowInput::Page { page_id, entries }) => {
                    held = Some((
                        *page_id,
                        entries
                            .iter()
                            .map(|e| RowEntry {
                                key: e.key.as_slice(),
                                value: e.value.as_slice(),
                                doc_id: e.doc_id.as_deref(),
                                deleted: e.deleted,
                                version: e.version,
                            })
                            .collect(),
                        None,
                    ));
                    replay_held(&mut shadow_drv, &held, b, &mut shadow_sink)
                }
                Some(OwnedShadowInput::MaskedPage {
                    page_id,
                    entries,
                    mask,
                }) => {
                    held = Some((
                        *page_id,
                        entries
                            .iter()
                            .map(|e| RowEntry {
                                key: e.key.as_slice(),
                                value: e.value.as_slice(),
                                doc_id: e.doc_id.as_deref(),
                                deleted: e.deleted,
                                version: e.version,
                            })
                            .collect(),
                        Some(mask.as_slice()),
                    ));
                    replay_held(&mut shadow_drv, &held, b, &mut shadow_sink)
                }
                Some(OwnedShadowInput::Same) => {
                    replay_held(&mut shadow_drv, &held, b, &mut shadow_sink)
                }
                None if tail => replay_held(&mut shadow_drv, &held, b, &mut shadow_sink),
                None => shadow_drv.resume(None, b, &mut shadow_sink),
                Some(OwnedShadowInput::DecodedRows { rows, eof }) => {
                    held = None;
                    shadow_drv.resume(
                        Some(ResumeInput::DecodedRows {
                            rows: rows.clone(),
                            eof: *eof,
                        }),
                        b,
                        &mut shadow_sink,
                    )
                }
                Some(OwnedShadowInput::Keys(k)) => {
                    shadow_drv.resume(Some(ResumeInput::Keys(k.clone())), b, &mut shadow_sink)
                }
                Some(OwnedShadowInput::HostColumns(hc)) => shadow_drv.resume(
                    Some(ResumeInput::HostColumns(hc.clone())),
                    b,
                    &mut shadow_sink,
                ),
                Some(OwnedShadowInput::AccessMask(mask)) => shadow_drv.resume(
                    Some(ResumeInput::AccessMask(mask.as_slice())),
                    b,
                    &mut shadow_sink,
                ),
            };
            match res {
                Ok(Step::Done) => break,
                Ok(_) => {}
                Err(_) => {
                    shadow_errored = true;
                    break;
                }
            }
        }
        if native_errored != shadow_errored
            || (!native_errored && rec.native_rows != shadow_sink.rows)
        {
            self.report_shadow_mismatch();
        }
    }

    /// Configure how [`sagax_plan::PlanNode::AccessGate`] behaves for this run.
    pub fn set_access_mode(&mut self, mode: AccessGateMode) {
        self.driver.set_access_mode(mode);
    }

    /// Current [`AccessGateMode`] of this run.
    pub fn access_mode(&self) -> AccessGateMode {
        self.driver.access_mode()
    }

    /// Borrow the active candidate row IDs awaiting a bitmask after [`Step::NeedAccessMask`].
    pub fn pending_access_ids(&self) -> &[u64] {
        self.driver.pending_access_ids()
    }

    /// Return this run's internal [`sagax_vm::DriverScratch`] into `workspace` for zero-alloc reuse on the
    /// next warm hit.
    pub fn recycle_into(self, workspace: &mut Workspace) {
        workspace.scratch = Some(self.driver.into_scratch());
    }

    /// Report a shadow comparison mismatch detected by the host, disabling native code on this plan.
    pub fn report_shadow_mismatch(&self) {
        self.record.get().native_slot.store_none();
        self.engine
            .shadow_mismatches
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Access per-operator counters and run statistics.
    pub fn stats(&self) -> &RunStats {
        self.driver.stats()
    }

    /// Number of `IN` and `LIKE` parameter tables built in this run.
    pub fn param_table_builds(&self) -> u64 {
        self.driver.param_table_builds()
    }

    /// Number of owned copies of an argument made for a dialect call in this run (at most one per
    /// argument).
    pub fn param_cache_fills(&self) -> u64 {
        self.driver.param_cache_fills()
    }
}

/// One replay call passing the held page again, or nothing when the replay holds none.
fn replay_held(
    drv: &mut PipelineDriver<'_>,
    held: &Option<(u64, Vec<RowEntry<'_>>, Option<&[u64]>)>,
    budget: usize,
    sink: &mut MemoryRowSink,
) -> Result<Step> {
    let input = held.as_ref().map(|(page_id, entries, mask)| {
        let page = RowPage {
            page_id: *page_id,
            entries,
        };
        match mask {
            Some(mask) => ResumeInput::MaskedPage { page, mask },
            None => ResumeInput::Page(page),
        }
    });
    drv.resume(input, budget, sink)
}

fn snapshot_resume_input(inp: &ResumeInput<'_>) -> OwnedShadowInput {
    match inp {
        ResumeInput::Page(p) => OwnedShadowInput::Page {
            page_id: p.page_id,
            entries: p
                .entries
                .iter()
                .map(|e| OwnedShadowEntry {
                    key: e.key.to_vec(),
                    value: e.value.to_vec(),
                    doc_id: e.doc_id.map(|d| d.to_vec()),
                    deleted: e.deleted,
                    version: e.version,
                })
                .collect(),
        },
        ResumeInput::MaskedPage { page: p, mask } => OwnedShadowInput::MaskedPage {
            page_id: p.page_id,
            entries: p
                .entries
                .iter()
                .map(|e| OwnedShadowEntry {
                    key: e.key.to_vec(),
                    value: e.value.to_vec(),
                    doc_id: e.doc_id.map(|d| d.to_vec()),
                    deleted: e.deleted,
                    version: e.version,
                })
                .collect(),
            mask: mask.to_vec(),
        },
        ResumeInput::Batch(b) => snapshot_batch(b),
        ResumeInput::CheckedBatch(c) => snapshot_batch(c.batch()),
        ResumeInput::DecodedRows { rows, eof } => OwnedShadowInput::DecodedRows {
            rows: rows.clone(),
            eof: *eof,
        },
        ResumeInput::Keys(k) => OwnedShadowInput::Keys(k.clone()),
        ResumeInput::HostColumns(hc) => OwnedShadowInput::HostColumns(hc.clone()),
        ResumeInput::AccessMask(mask) => OwnedShadowInput::AccessMask(mask.to_vec()),
    }
}

fn snapshot_batch(b: &sagax_data::ColumnBatch<'_>) -> OwnedShadowInput {
    let fids: Vec<sagax_core::FieldId> = b.columns.iter().map(|(id, _)| *id).collect();
    let col_types: Vec<DataType> = b
        .columns
        .iter()
        .map(|(_, buf)| match buf {
            sagax_data::ColumnBufferRef::Bool { .. } => DataType::Bool,
            sagax_data::ColumnBufferRef::Int64 { .. } => DataType::Int64,
            sagax_data::ColumnBufferRef::Float64 { .. } => DataType::Float64,
            sagax_data::ColumnBufferRef::Timestamp { .. } => DataType::Timestamp,
            sagax_data::ColumnBufferRef::Utf8 { .. } => DataType::String,
            sagax_data::ColumnBufferRef::Binary { .. } => DataType::Bytes,
            sagax_data::ColumnBufferRef::FixedVector { dim, .. } => DataType::FixedVector(*dim),
            sagax_data::ColumnBufferRef::Json { .. } => DataType::Json,
            sagax_data::ColumnBufferRef::Null { .. } => DataType::Null,
            sagax_data::ColumnBufferRef::List { .. } => DataType::List(Box::new(DataType::Null)),
        })
        .collect();
    let mut chunk = sagax_data::DataChunk::with_schema(&col_types, b.len);
    let ok = b.check_columns(&fids).is_ok()
        // SAFETY: just checked; the rows are copied out below, before `b` is released.
        && unsafe { b.bind_range(&fids, 0, b.len, &mut chunk) }.is_ok();
    let mut rows = Vec::new();
    if ok {
        for ri in 0..b.len {
            let mut row = Vec::with_capacity(chunk.columns.len());
            for col in &chunk.columns {
                row.push(unsafe { col.get_scalar(ri) });
            }
            rows.push(row);
        }
    }
    OwnedShadowInput::DecodedRows { rows, eof: false }
}

fn scalar_to_param(s: &ScalarValue) -> ParamValue<'_> {
    match s {
        ScalarValue::Null => ParamValue::Null,
        ScalarValue::Bool(b) => ParamValue::Bool(*b),
        ScalarValue::Int64(i) => ParamValue::Int64(*i),
        ScalarValue::Float64(f) => ParamValue::Float64(*f),
        ScalarValue::Timestamp(t) => ParamValue::Timestamp(*t),
        ScalarValue::String(v) => ParamValue::String(v.as_str()),
        ScalarValue::Bytes(v) => ParamValue::Bytes(v.as_slice()),
        ScalarValue::Json(v) => ParamValue::Json(v),
        ScalarValue::List(v) => ParamValue::List(v.as_slice()),
        ScalarValue::FixedVector(v) => ParamValue::FixedVector(v.as_slice()),
    }
}
