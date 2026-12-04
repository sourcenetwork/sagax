//! The running state machine of one query: [`QueryRun`], and the optional shadow check of a native
//! run against the interpreter.

use core::sync::atomic::Ordering;
use std::sync::Arc;

use sagax_cache::{LoadedKernel, PlanRecord};
use sagax_core::{DataType, ParamValue, Result, RunStats, ScalarValue};
use sagax_data::{RowEntry, RowPage};
use sagax_jit::LoadMode;
use sagax_vm::state::NativeHooks;
use sagax_vm::{
    DriverScratch, MemoryRowSink, PipelineDriver, ResumeInput, RowSink, SinkStatus, Step,
};

use crate::dissemination::infer_engine_compile_spec;
use crate::engine::{EngineInner, Workspace, hooks_for_kernel};

#[derive(Clone)]
pub(crate) enum OwnedShadowInput {
    Page {
        page_id: u64,
        entries: Vec<(Vec<u8>, Vec<u8>)>,
    },
    DecodedRows {
        rows: Vec<Vec<ScalarValue>>,
        eof: bool,
    },
    Keys(Vec<(ScalarValue, Vec<ScalarValue>)>),
    HostColumns(Vec<Vec<ScalarValue>>),
}

pub(crate) struct ShadowRecorder {
    pub(crate) params: Vec<ScalarValue>,
    pub(crate) inputs: Vec<(Option<OwnedShadowInput>, usize)>,
    pub(crate) native_rows: Vec<Vec<ScalarValue>>,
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

/// Active query execution state machine driven by `resume`.
pub struct QueryRun<'p> {
    pub(crate) engine: Arc<EngineInner>,
    pub(crate) record: Arc<PlanRecord>,
    pub(crate) driver: PipelineDriver<'p>,
    pub(crate) _held_kernel: Option<LoadedKernel>,
    pub(crate) shadow: Option<ShadowRecorder>,
    pub(crate) finished: bool,
}

impl QueryRun<'_> {
    /// Run one bounded step (`<= budget_rows`) over `input`, writing output to `sink`.
    ///
    /// Checks `record.native_slot` at every step boundary so running queries both upgrade
    /// to newly compiled native code and downgrade safely to Interpreter if disabled or evicted.
    pub fn resume(
        &mut self,
        input: Option<ResumeInput<'_>>,
        budget_rows: usize,
        sink: &mut dyn RowSink,
    ) -> Result<Step> {
        // Bidirectional tier switch check at step boundary.
        match self.record.native_slot.load() {
            Some(guard) => {
                let entry_changed = self
                    ._held_kernel
                    .as_ref()
                    .is_none_or(|h| h.entry_ptr() != guard.entry_ptr());
                if entry_changed {
                    let kernel = (*guard).clone();
                    drop(guard);
                    if let Some(hooks) =
                        hooks_for_kernel(&self.engine, &self.record.program, &kernel)
                    {
                        self.driver.set_native_hooks(hooks);
                        self._held_kernel = Some(kernel);
                    }
                }
            }
            None => {
                if self._held_kernel.is_some() {
                    self.driver.set_native_hooks(NativeHooks::default());
                    self._held_kernel = None;
                }
            }
        }

        if let Some(rec) = &mut self.shadow {
            let owned_inp = input.as_ref().map(snapshot_resume_input);
            rec.inputs.push((owned_inp, budget_rows));
        }

        let res = if let Some(rec) = &mut self.shadow {
            let mut proxy = ShadowSinkProxy {
                inner: sink,
                captured: &mut rec.native_rows,
            };
            self.driver.resume(input, budget_rows, &mut proxy)
        } else {
            self.driver.resume(input, budget_rows, sink)
        };

        let step = match res {
            Ok(s) => s,
            Err(e) => {
                if self.shadow.is_some() {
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
            let rows = stats.total_rows_in.max(1);
            let est_ns = rows.saturating_mul(25).saturating_add(200);
            let tick = self.engine.cache.next_tick();
            self.record.record_run(rows, est_ns, tick);

            let total_ns = self.record.interp_cost_ns.load(Ordering::Relaxed);
            if total_ns >= self.engine.compile_threshold_ns
                && self.record.in_index.load(Ordering::Acquire)
                && self.record.native_slot.load().is_none()
            {
                if self.record.disk_loc.load().is_some() {
                    let _ = self
                        .engine
                        .cache
                        .request_verify_disk(Arc::clone(&self.record));
                } else if self.engine.cache.load_mode() != LoadMode::InterpreterOnly
                    && !self.record.compile_requested.load(Ordering::Acquire)
                    && let Some(spec) =
                        infer_engine_compile_spec(&self.engine, &self.record.program)
                {
                    self.engine
                        .cache
                        .request_compile(Arc::clone(&self.record), spec);
                }
            }
        }
        Ok(step)
    }

    fn verify_shadow_result(&mut self, native_errored: bool) {
        let Some(rec) = self.shadow.take() else {
            return;
        };
        let borrowed: Vec<ParamValue<'_>> = rec.params.iter().map(scalar_to_param).collect();
        let dia = Arc::clone(&*self.engine.dialect.load());
        let lay = Arc::clone(&*self.engine.layouts.load());
        let fb = self.engine.fallback.load().map(|g| Arc::clone(&*g));
        let kb = self.engine.key_bounds.load().map(|g| Arc::clone(&*g));
        let Ok(mut shadow_drv) = PipelineDriver::new_with_scratch(
            Arc::clone(&self.record.program),
            &borrowed,
            dia,
            lay,
            fb,
            kb,
            Arc::clone(&self.engine.ledger),
            Arc::clone(&self.engine.spill),
            self.engine.simd,
            self.engine.knobs,
            NativeHooks::default(),
            self.engine.soft_spill_budget,
            DriverScratch::default(),
        ) else {
            return;
        };

        let mut shadow_sink = MemoryRowSink::default();
        let mut shadow_errored = false;
        let mut idx = 0usize;
        let mut guard_steps = 0usize;
        while guard_steps < rec.inputs.len().saturating_add(16) {
            guard_steps += 1;
            let (next_inp_owned, b) = if idx < rec.inputs.len() {
                idx += 1;
                (rec.inputs[idx - 1].0.clone(), rec.inputs[idx - 1].1)
            } else {
                (None, usize::MAX)
            };
            let res = match &next_inp_owned {
                None => shadow_drv.resume(None, b, &mut shadow_sink),
                Some(OwnedShadowInput::Page { page_id, entries }) => {
                    let borrowed_entries: Vec<RowEntry<'_>> = entries
                        .iter()
                        .map(|(k, v)| RowEntry {
                            key: k.as_slice(),
                            value: v.as_slice(),
                            doc_id: Some(k.as_slice()),
                            deleted: false,
                            version: 1,
                        })
                        .collect();
                    shadow_drv.resume(
                        Some(ResumeInput::Page(RowPage {
                            page_id: *page_id,
                            entries: &borrowed_entries,
                        })),
                        b,
                        &mut shadow_sink,
                    )
                }
                Some(OwnedShadowInput::DecodedRows { rows, eof }) => shadow_drv.resume(
                    Some(ResumeInput::DecodedRows {
                        rows: rows.clone(),
                        eof: *eof,
                    }),
                    b,
                    &mut shadow_sink,
                ),
                Some(OwnedShadowInput::Keys(k)) => {
                    shadow_drv.resume(Some(ResumeInput::Keys(k.clone())), b, &mut shadow_sink)
                }
                Some(OwnedShadowInput::HostColumns(hc)) => shadow_drv.resume(
                    Some(ResumeInput::HostColumns(hc.clone())),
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

    /// Return this run's internal [`DriverScratch`] into `workspace` for zero-alloc reuse on the
    /// next warm hit.
    pub fn recycle_into(self, workspace: &mut Workspace) {
        workspace.scratch = Some(self.driver.into_scratch());
    }

    /// Report a shadow comparison mismatch detected by the host, disabling native code on this plan.
    pub fn report_shadow_mismatch(&self) {
        self.record.native_slot.store_none();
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

fn snapshot_resume_input(inp: &ResumeInput<'_>) -> OwnedShadowInput {
    match inp {
        ResumeInput::Page(p) => OwnedShadowInput::Page {
            page_id: p.page_id,
            entries: p
                .entries
                .iter()
                .map(|e| (e.key.to_vec(), e.value.to_vec()))
                .collect(),
        },
        ResumeInput::Batch(b) => {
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
                    sagax_data::ColumnBufferRef::FixedVector { dim, .. } => {
                        DataType::FixedVector(*dim)
                    }
                    sagax_data::ColumnBufferRef::Json { .. } => DataType::Json,
                    sagax_data::ColumnBufferRef::Null { .. } => DataType::Null,
                    sagax_data::ColumnBufferRef::List { .. } => {
                        DataType::List(Box::new(DataType::Null))
                    }
                })
                .collect();
            let mut chunk = sagax_data::DataChunk::with_schema(&col_types, b.len);
            let ok = unsafe { b.load_chunk_range(&fids, 0, b.len, true, &mut chunk) }.is_ok();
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
        ResumeInput::DecodedRows { rows, eof } => OwnedShadowInput::DecodedRows {
            rows: rows.clone(),
            eof: *eof,
        },
        ResumeInput::Keys(k) => OwnedShadowInput::Keys(k.clone()),
        ResumeInput::HostColumns(hc) => OwnedShadowInput::HostColumns(hc.clone()),
    }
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
