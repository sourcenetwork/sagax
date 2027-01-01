//! The running state machine of one query: [`QueryRun`], and the optional shadow check of a native
//! run against the interpreter.

use core::sync::atomic::Ordering;
use std::sync::Arc;

use sagax_cache::PlanRecord;
use sagax_core::{
    FieldId, JsonValue, Ledger, ParamValue, Result, RunStats, SagaxError, SampleCounts, ScalarValue,
};
use sagax_data::native::NativePlan;
use sagax_data::{ColumnBatch, ColumnBufferRef, RowEntry, RowPage};
use sagax_jit::LoadMode;
use sagax_vm::state::NativeHooks;
use sagax_vm::{AccessGateMode, PipelineDriver, ResumeInput, RowSink, SinkStatus, Step};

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
pub(crate) enum OwnedShadowCol {
    Bool {
        bits: Vec<u8>,
        validity: Vec<u8>,
    },
    Int64 {
        values: Vec<i64>,
        validity: Vec<u8>,
    },
    Float64 {
        values: Vec<f64>,
        validity: Vec<u8>,
    },
    Timestamp {
        values: Vec<i64>,
        validity: Vec<u8>,
    },
    Utf8 {
        offsets: Vec<i32>,
        data: Vec<u8>,
        validity: Vec<u8>,
    },
    Binary {
        offsets: Vec<i32>,
        data: Vec<u8>,
        validity: Vec<u8>,
    },
    FixedVector {
        dim: u32,
        data: Vec<f32>,
        validity: Vec<u8>,
    },
    Json {
        values: Vec<JsonValue>,
        validity: Vec<u8>,
    },
    Null {
        len: usize,
    },
}

impl OwnedShadowCol {
    fn from_ref(buf: &ColumnBufferRef<'_>) -> Option<Self> {
        Some(match buf {
            ColumnBufferRef::Bool { bits, validity } => Self::Bool {
                bits: bits.to_vec(),
                validity: validity.to_vec(),
            },
            ColumnBufferRef::Int64 { values, validity } => Self::Int64 {
                values: values.to_vec(),
                validity: validity.to_vec(),
            },
            ColumnBufferRef::Float64 { values, validity } => Self::Float64 {
                values: values.to_vec(),
                validity: validity.to_vec(),
            },
            ColumnBufferRef::Timestamp { values, validity } => Self::Timestamp {
                values: values.to_vec(),
                validity: validity.to_vec(),
            },
            ColumnBufferRef::Utf8 {
                offsets,
                data,
                validity,
            } => Self::Utf8 {
                offsets: offsets.to_vec(),
                data: data.to_vec(),
                validity: validity.to_vec(),
            },
            ColumnBufferRef::Binary {
                offsets,
                data,
                validity,
            } => Self::Binary {
                offsets: offsets.to_vec(),
                data: data.to_vec(),
                validity: validity.to_vec(),
            },
            ColumnBufferRef::FixedVector {
                dim,
                data,
                validity,
            } => Self::FixedVector {
                dim: *dim,
                data: data.to_vec(),
                validity: validity.to_vec(),
            },
            ColumnBufferRef::Json { values, validity } => Self::Json {
                values: values.to_vec(),
                validity: validity.to_vec(),
            },
            ColumnBufferRef::Null { len } => Self::Null { len: *len },
            ColumnBufferRef::List { .. } => return None,
        })
    }

    fn as_ref(&self) -> ColumnBufferRef<'_> {
        match self {
            Self::Bool { bits, validity } => ColumnBufferRef::Bool { bits, validity },
            Self::Int64 { values, validity } => ColumnBufferRef::Int64 { values, validity },
            Self::Float64 { values, validity } => ColumnBufferRef::Float64 { values, validity },
            Self::Timestamp { values, validity } => ColumnBufferRef::Timestamp { values, validity },
            Self::Utf8 {
                offsets,
                data,
                validity,
            } => ColumnBufferRef::Utf8 {
                offsets,
                data,
                validity,
            },
            Self::Binary {
                offsets,
                data,
                validity,
            } => ColumnBufferRef::Binary {
                offsets,
                data,
                validity,
            },
            Self::FixedVector {
                dim,
                data,
                validity,
            } => ColumnBufferRef::FixedVector {
                dim: *dim,
                data,
                validity,
            },
            Self::Json { values, validity } => ColumnBufferRef::Json { values, validity },
            Self::Null { len } => ColumnBufferRef::Null { len: *len },
        }
    }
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
    Batch {
        columns: Vec<(FieldId, OwnedShadowCol)>,
        len: usize,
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

/// Upper bound on bytes retained by one best-effort [`ShadowRecorder`] sample.
const MAX_SHADOW_BYTES: usize = 8 * 1024 * 1024;

pub(crate) struct ShadowRecorder {
    pub(crate) params: Vec<ScalarValue>,
    pub(crate) inputs: Vec<(Option<OwnedShadowInput>, usize)>,
    pub(crate) native_rows: Vec<Vec<ScalarValue>>,
    /// 1-based emitted row counts where the live sink returned [`SinkStatus::Full`].
    pub(crate) full_at: Vec<usize>,
    /// Whether the last step asked for new input, so a page or batch now is a new one.
    pub(crate) expect_new: bool,
    /// Identity of the page or batch last recorded, so only that very input counts as the same.
    pub(crate) last_id: Option<InputIdent>,
    ledger: Arc<dyn Ledger>,
    charged: usize,
}

impl Drop for ShadowRecorder {
    fn drop(&mut self) {
        if self.charged > 0 {
            self.ledger.release(self.charged);
            self.charged = 0;
        }
    }
}

impl ShadowRecorder {
    pub(crate) fn new(params: &[ParamValue<'_>], ledger: Arc<dyn Ledger>) -> Self {
        Self {
            params: params.iter().map(|p| p.to_owned()).collect(),
            inputs: Vec::new(),
            native_rows: Vec::new(),
            full_at: Vec::new(),
            expect_new: true,
            last_id: None,
            ledger,
            charged: 0,
        }
    }

    fn charge(&mut self, bytes: usize) -> bool {
        if bytes == 0 {
            return true;
        }
        if self.charged.saturating_add(bytes) > MAX_SHADOW_BYTES {
            return false;
        }
        if self.ledger.try_reserve(bytes).is_err() {
            return false;
        }
        self.charged += bytes;
        true
    }
}

/// Where a page or batch lives and how long it is: kind, address, length and a page id or column
/// count. Compared, never dereferenced.
pub(crate) type InputIdent = (u8, usize, usize, u64);

fn input_ident(inp: &ResumeInput<'_>) -> Option<InputIdent> {
    match inp {
        ResumeInput::Page(p) => Some((0, p.entries.as_ptr() as usize, p.entries.len(), p.page_id)),
        ResumeInput::MaskedPage { page: p, mask } => Some((
            2,
            p.entries.as_ptr() as usize ^ (mask.as_ptr() as usize).rotate_left(17),
            p.entries.len(),
            p.page_id ^ ((mask.len() as u64).rotate_left(32)),
        )),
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
    full_at: &'a mut Vec<usize>,
}

impl RowSink for ShadowSinkProxy<'_> {
    fn open_list(&mut self) -> Result<()> {
        self.inner.open_list()
    }

    fn emit_row(&mut self, row: &[ScalarValue]) -> Result<SinkStatus> {
        self.captured.push(row.to_vec());
        let status = self.inner.emit_row(row)?;
        if status == SinkStatus::Full {
            self.full_at.push(self.captured.len());
        }
        Ok(status)
    }

    fn close_list(&mut self) -> Result<()> {
        self.inner.close_list()
    }
}

struct ReplayRowSink {
    rows: Vec<Vec<ScalarValue>>,
    full_at: Vec<usize>,
    next_full: usize,
}

impl RowSink for ReplayRowSink {
    fn emit_row(&mut self, row: &[ScalarValue]) -> Result<SinkStatus> {
        self.rows.push(row.to_vec());
        if self.full_at.get(self.next_full) == Some(&self.rows.len()) {
            self.next_full += 1;
            return Ok(SinkStatus::Full);
        }
        Ok(SinkStatus::Ok)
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
    pub(crate) shadow: Option<Box<ShadowRecorder>>,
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
    /// A call that returns an error ends the run: every later call returns the same error and
    /// emits nothing. To go on, start a new run, with the input corrected.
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
            let mut snapshot_ok = true;
            let owned_inp = input.as_ref().and_then(|inp| {
                if ident.is_some() && !rec.expect_new && ident == rec.last_id {
                    Some(OwnedShadowInput::Same)
                } else {
                    let est = estimate_resume_input_bytes(inp);
                    if !rec.charge(est) {
                        snapshot_ok = false;
                        return None;
                    }
                    match snapshot_resume_input(inp) {
                        Some(s) => Some(s),
                        None => {
                            snapshot_ok = false;
                            None
                        }
                    }
                }
            });
            if !snapshot_ok {
                self.shadow = None;
            } else {
                if ident.is_some() {
                    rec.last_id = ident;
                }
                rec.inputs.push((owned_inp, budget_rows));
            }
        }

        let res = if let Some(rec) = &mut self.shadow {
            let mut proxy = ShadowSinkProxy {
                inner: sink,
                captured: &mut rec.native_rows,
                full_at: &mut rec.full_at,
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
                Ok(Step::NeedPage(_) | Step::NeedKeys(_) | Step::Host(_) | Step::NeedAccessMask(_))
            );
        }

        let step = match res {
            Ok(s) => s,
            Err(e) => {
                // A host contract error is not a native divergence, and it ends the run before
                // the recorded inputs reach the shadow's end: drop the sample.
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
        let Some(mut rec) = self.shadow.take() else {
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
        let Ok(()) = shadow_drv.set_access_mode(self.driver.access_mode()) else {
            return;
        };

        let mut shadow_sink = ReplayRowSink {
            rows: Vec::new(),
            full_at: core::mem::take(&mut rec.full_at),
            next_full: 0,
        };
        let mut shadow_errored = false;
        let mut idx = 0usize;
        let mut guard_steps = 0usize;
        // The page or batch the replay holds: passed again on every call until the next one arrives.
        let mut held: Option<HeldShadowInput<'_>> = None;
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
                    held = Some(HeldShadowInput::Page {
                        page_id: *page_id,
                        entries: entries
                            .iter()
                            .map(|e| RowEntry {
                                key: e.key.as_slice(),
                                value: e.value.as_slice(),
                                doc_id: e.doc_id.as_deref(),
                                deleted: e.deleted,
                                version: e.version,
                            })
                            .collect(),
                        mask: None,
                    });
                    replay_held(&mut shadow_drv, &held, b, &mut shadow_sink)
                }
                Some(OwnedShadowInput::MaskedPage {
                    page_id,
                    entries,
                    mask,
                }) => {
                    held = Some(HeldShadowInput::Page {
                        page_id: *page_id,
                        entries: entries
                            .iter()
                            .map(|e| RowEntry {
                                key: e.key.as_slice(),
                                value: e.value.as_slice(),
                                doc_id: e.doc_id.as_deref(),
                                deleted: e.deleted,
                                version: e.version,
                            })
                            .collect(),
                        mask: Some(mask.as_slice()),
                    });
                    replay_held(&mut shadow_drv, &held, b, &mut shadow_sink)
                }
                Some(OwnedShadowInput::Batch { columns, len }) => {
                    held = Some(HeldShadowInput::Batch {
                        columns: columns.iter().map(|(id, c)| (*id, c.as_ref())).collect(),
                        len: *len,
                    });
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
    ///
    /// Must be called before the first [`Self::resume`]; changing the access mode mid-run returns
    /// [`SagaxError::Protocol`].
    pub fn set_access_mode(&mut self, mode: AccessGateMode) -> Result<()> {
        self.driver.set_access_mode(mode)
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

enum HeldShadowInput<'a> {
    Page {
        page_id: u64,
        entries: Vec<RowEntry<'a>>,
        mask: Option<&'a [u64]>,
    },
    Batch {
        columns: Vec<(FieldId, ColumnBufferRef<'a>)>,
        len: usize,
    },
}

/// One replay call passing the held page or batch again, or nothing when the replay holds none.
fn replay_held(
    drv: &mut PipelineDriver<'_>,
    held: &Option<HeldShadowInput<'_>>,
    budget: usize,
    sink: &mut ReplayRowSink,
) -> Result<Step> {
    let input = held.as_ref().map(|h| match h {
        HeldShadowInput::Page {
            page_id,
            entries,
            mask,
        } => {
            let page = RowPage {
                page_id: *page_id,
                entries,
            };
            match mask {
                Some(mask) => ResumeInput::MaskedPage { page, mask },
                None => ResumeInput::Page(page),
            }
        }
        HeldShadowInput::Batch { columns, len } => {
            ResumeInput::Batch(ColumnBatch { columns, len: *len })
        }
    });
    drv.resume(input, budget, sink)
}

fn estimate_resume_input_bytes(inp: &ResumeInput<'_>) -> usize {
    match inp {
        ResumeInput::Page(p) => p
            .entries
            .iter()
            .map(|e| e.key.len() + e.value.len() + e.doc_id.map_or(0, <[u8]>::len) + 64)
            .sum(),
        ResumeInput::MaskedPage { page: p, mask } => {
            p.entries
                .iter()
                .map(|e| e.key.len() + e.value.len() + e.doc_id.map_or(0, <[u8]>::len) + 64)
                .sum::<usize>()
                + mask.len() * 8
        }
        ResumeInput::Batch(b) => estimate_batch_bytes(b),
        ResumeInput::CheckedBatch(c) => estimate_batch_bytes(c.batch()),
        ResumeInput::DecodedRows { rows, .. } => rows
            .iter()
            .map(|r| r.len() * size_of::<ScalarValue>() + 24)
            .sum(),
        ResumeInput::Keys(k) => k
            .iter()
            .map(|(_, r)| (r.len() + 1) * size_of::<ScalarValue>() + 24)
            .sum(),
        ResumeInput::HostColumns(hc) => hc
            .iter()
            .map(|r| r.len() * size_of::<ScalarValue>() + 24)
            .sum(),
        ResumeInput::AccessMask(mask) => mask.len() * 8,
        _ => 0,
    }
}

fn estimate_batch_bytes(b: &sagax_data::ColumnBatch<'_>) -> usize {
    b.columns
        .iter()
        .map(|(_, buf)| match buf {
            ColumnBufferRef::Bool { bits, validity } => bits.len() + validity.len(),
            ColumnBufferRef::Int64 { values, validity }
            | ColumnBufferRef::Timestamp { values, validity } => values.len() * 8 + validity.len(),
            ColumnBufferRef::Float64 { values, validity } => values.len() * 8 + validity.len(),
            ColumnBufferRef::Utf8 {
                offsets,
                data,
                validity,
            }
            | ColumnBufferRef::Binary {
                offsets,
                data,
                validity,
            } => offsets.len() * 4 + data.len() + validity.len(),
            ColumnBufferRef::FixedVector { data, validity, .. } => data.len() * 4 + validity.len(),
            ColumnBufferRef::Json { values, validity } => {
                core::mem::size_of_val(*values) + validity.len()
            }
            ColumnBufferRef::Null { .. } | ColumnBufferRef::List { .. } => 0,
        })
        .sum()
}

fn snapshot_resume_input(inp: &ResumeInput<'_>) -> Option<OwnedShadowInput> {
    Some(match inp {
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
        ResumeInput::Batch(b) => snapshot_batch(b)?,
        ResumeInput::CheckedBatch(c) => snapshot_batch(c.batch())?,
        ResumeInput::DecodedRows { rows, eof } => OwnedShadowInput::DecodedRows {
            rows: rows.clone(),
            eof: *eof,
        },
        ResumeInput::Keys(k) => OwnedShadowInput::Keys(k.clone()),
        ResumeInput::HostColumns(hc) => OwnedShadowInput::HostColumns(hc.clone()),
        ResumeInput::AccessMask(mask) => OwnedShadowInput::AccessMask(mask.to_vec()),
        _ => return None,
    })
}

fn snapshot_batch(b: &sagax_data::ColumnBatch<'_>) -> Option<OwnedShadowInput> {
    let mut owned_cols = Vec::with_capacity(b.columns.len());
    for (fid, buf) in b.columns {
        owned_cols.push((*fid, OwnedShadowCol::from_ref(buf)?));
    }
    Some(OwnedShadowInput::Batch {
        columns: owned_cols,
        len: b.len,
    })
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
