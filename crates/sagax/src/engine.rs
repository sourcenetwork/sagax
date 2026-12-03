//! Public engine, worker workspace, prepared plan handle, shadow verifier, and query run driver.

use core::marker::PhantomData;
use core::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use kovan::{Atom, AtomOption};
use sagax_cache::cache::{CompileSpec, infer_compile_spec_for_program, infer_multi_filter_terms};
use sagax_cache::{CacheConfig, CacheMetrics, FileOps, LoadedKernel, PlanRecord, QueryCache};
use sagax_core::{
    Catalog, DataType, Dialect, JobNotifier, KeyBounds, Ledger, MemorySpillStore, NoopNotifier,
    ParamValue, Result, RunStats, SagaxError, ScalarValue, SimdTier, SpillStore, UnlimitedLedger,
};
use sagax_data::layout::{FieldEncoding, LayoutEncoding};
use sagax_data::{FallbackDecoder, LayoutId, LayoutRegistry, RowEntry, RowPage};
use sagax_jit::compiler::TaggedDecodeSpec;
use sagax_jit::{HelperTable, JitCompiler, KernelClass, LoadMode};
use sagax_plan::{PlanBuilder, PlanKey, PlanSpec, TypeChecker, decode_plan};
use sagax_simd::SimdTable;
use sagax_vm::bytecode::PipelineSource;
use sagax_vm::state::{ExecutionKnobs, NativeHooks};
use sagax_vm::{
    BytecodeProgram, DriverScratch, MemoryRowSink, PipelineDriver, PlanLowerer, ResumeInput,
    RowSink, SinkStatus, Step,
};

/// Optional production shadow mode sampling native outputs against the interpreter.
#[derive(Clone, Copy, Debug)]
pub struct ShadowConfig {
    /// Sample 1 out of every `sample_every` native queries (`1` = check every query).
    pub sample_every: u64,
}

/// Snapshot of engine and query-cache metrics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EngineMetricsSnapshot {
    /// Query cache metrics.
    pub cache: CacheMetrics,
    /// Active SIMD tier.
    pub simd_tier: SimdTier,
    /// Active native load mode.
    pub load_mode: LoadMode,
    /// Total shadow-mode mismatches detected (each disables that kernel's native slot).
    pub shadow_mismatches: u64,
}

struct EngineInner {
    catalog: Atom<Arc<dyn Catalog>>,
    dialect: Atom<Arc<dyn Dialect>>,
    layouts: Atom<Arc<LayoutRegistry>>,
    fallback: AtomOption<Arc<dyn FallbackDecoder>>,
    key_bounds: AtomOption<Arc<dyn KeyBounds>>,
    ledger: Arc<dyn Ledger>,
    spill: Arc<dyn SpillStore>,
    cache: QueryCache,
    simd: SimdTable,
    compiler: Option<JitCompiler>,
    helpers: Box<HelperTable>,
    knobs: ExecutionKnobs,
    soft_spill_budget: usize,
    compile_threshold_ns: u64,
    force_jit_multi_filter: bool,
    shadow: Option<ShadowConfig>,
    shadow_mismatches: AtomicU64,
    shadow_counter: AtomicU64,
}

/// Thread-safe (`Send + Sync`) query compilation and execution engine (one per database).
#[derive(Clone)]
pub struct Engine {
    inner: Arc<EngineInner>,
}

/// Builder configuring [`Engine`] plugs, cache bounds, SIMD cap, and compilation thresholds.
pub struct EngineBuilder {
    catalog: Option<Arc<dyn Catalog>>,
    dialect: Option<Arc<dyn Dialect>>,
    layouts: Option<Arc<LayoutRegistry>>,
    fallback: Option<Arc<dyn FallbackDecoder>>,
    key_bounds: Option<Arc<dyn KeyBounds>>,
    ledger: Option<Arc<dyn Ledger>>,
    spill: Option<Arc<dyn SpillStore>>,
    jobs: Option<Arc<dyn JobNotifier>>,
    cache: Option<CacheConfig>,
    file_ops: Option<Arc<dyn FileOps>>,
    max_simd: SimdTier,
    knobs: ExecutionKnobs,
    soft_spill_budget: usize,
    compile_threshold_ns: u64,
    force_jit_multi_filter: bool,
    shadow: Option<ShadowConfig>,
}

impl Default for EngineBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl EngineBuilder {
    /// Start configuring a new [`Engine`].
    pub fn new() -> Self {
        Self {
            catalog: None,
            dialect: None,
            layouts: None,
            fallback: None,
            key_bounds: None,
            ledger: None,
            spill: None,
            jobs: None,
            cache: None,
            file_ops: None,
            max_simd: SimdTier::Avx512,
            knobs: ExecutionKnobs::default(),
            soft_spill_budget: 64 * 1024 * 1024,
            compile_threshold_ns: 50_000,
            force_jit_multi_filter: false,
            shadow: None,
        }
    }

    /// Provide the host [`Catalog`] (required).
    pub fn catalog(mut self, catalog: Arc<dyn Catalog>) -> Self {
        self.catalog = Some(catalog);
        self
    }

    /// Provide the host [`Dialect`] (required).
    pub fn dialect(mut self, dialect: Arc<dyn Dialect>) -> Self {
        self.dialect = Some(dialect);
        self
    }

    /// Provide the host [`LayoutRegistry`] (optional, defaults to empty for pure column hosts).
    pub fn layouts(mut self, layouts: Arc<LayoutRegistry>) -> Self {
        self.layouts = Some(layouts);
        self
    }

    /// Provide an optional per-row [`FallbackDecoder`].
    pub fn fallback_decoder(mut self, fallback: Arc<dyn FallbackDecoder>) -> Self {
        self.fallback = Some(fallback);
        self
    }

    /// Provide an optional [`KeyBounds`] encoder for index scan range bounds.
    pub fn key_bounds(mut self, key_bounds: Arc<dyn KeyBounds>) -> Self {
        self.key_bounds = Some(key_bounds);
        self
    }

    /// Provide the host memory [`Ledger`] (optional, defaults to [`UnlimitedLedger`]).
    pub fn ledger(mut self, ledger: Arc<dyn Ledger>) -> Self {
        self.ledger = Some(ledger);
        self
    }

    /// Provide the host [`SpillStore`] (optional, defaults to [`MemorySpillStore`]).
    pub fn spill_store(mut self, spill: Arc<dyn SpillStore>) -> Self {
        self.spill = Some(spill);
        self
    }

    /// Provide the host [`JobNotifier`] nudge callback (optional, defaults to [`NoopNotifier`]).
    pub fn jobs(mut self, jobs: Arc<dyn JobNotifier>) -> Self {
        self.jobs = Some(jobs);
        self
    }

    /// Provide the validated [`CacheConfig`] (required).
    pub fn cache(mut self, cache: CacheConfig) -> Self {
        self.cache = Some(cache);
        self
    }

    /// Inject custom [`FileOps`] (primarily for crash/fault-injection testing).
    pub fn file_ops(mut self, file_ops: Arc<dyn FileOps>) -> Self {
        self.file_ops = Some(file_ops);
        self
    }

    /// Cap the maximum SIMD tier selected at startup.
    pub fn max_simd(mut self, tier: SimdTier) -> Self {
        self.max_simd = tier;
        self
    }

    /// Set execution chunk/adaptivity knobs.
    pub fn knobs(mut self, knobs: ExecutionKnobs) -> Self {
        self.knobs = knobs;
        self
    }

    /// Soft memory ceiling per blocking operator before spilling to `SpillStore`.
    pub fn soft_spill_budget(mut self, bytes: usize) -> Self {
        self.soft_spill_budget = bytes;
        self
    }

    /// Cumulative estimated interpreter nanoseconds threshold triggering background native compile.
    pub fn compile_threshold_ns(mut self, ns: u64) -> Self {
        self.compile_threshold_ns = ns;
        self
    }

    /// Override the Phase 0 E5 policy so `<=4` `i64` predicates still compile to `MultiFilter`
    /// even on AVX-512 hosts (useful for testing/benchmarking native filter kernels).
    pub fn force_jit_multi_filter(mut self, force: bool) -> Self {
        self.force_jit_multi_filter = force;
        self
    }

    /// Enable shadow verification sampling native kernels against the interpreter.
    pub fn shadow(mut self, shadow: ShadowConfig) -> Self {
        self.shadow = Some(shadow);
        self
    }

    /// Alias for [`EngineBuilder::shadow`].
    pub fn shadow_mode(mut self, shadow: ShadowConfig) -> Self {
        self.shadow = Some(shadow);
        self
    }

    /// Build the [`Engine`], acquiring any cache directory lock and probing load mode off workers.
    pub fn build(self) -> Result<Engine> {
        let catalog = self
            .catalog
            .ok_or_else(|| SagaxError::InvalidCacheConfig("catalog is required".to_owned()))?;
        let dialect = self
            .dialect
            .ok_or_else(|| SagaxError::InvalidCacheConfig("dialect is required".to_owned()))?;
        let layouts = self
            .layouts
            .unwrap_or_else(|| Arc::new(LayoutRegistry::new()));
        let ledger = self
            .ledger
            .unwrap_or_else(|| Arc::new(UnlimitedLedger::new()));
        let spill = self
            .spill
            .unwrap_or_else(|| Arc::new(MemorySpillStore::new()));
        let jobs = self.jobs.unwrap_or_else(|| Arc::new(NoopNotifier));
        let cache_cfg = self
            .cache
            .ok_or_else(|| SagaxError::InvalidCacheConfig("cache config is required".to_owned()))?;

        let cache = QueryCache::open(cache_cfg, Arc::clone(&ledger), jobs, self.file_ops)?;
        let compiler = if cache.load_mode() != LoadMode::InterpreterOnly {
            JitCompiler::new().ok()
        } else {
            None
        };
        let fallback_opt = match self.fallback {
            Some(fb) => AtomOption::some(fb),
            None => AtomOption::none(),
        };
        let kb_opt = match self.key_bounds {
            Some(kb) => AtomOption::some(kb),
            None => AtomOption::none(),
        };

        Ok(Engine {
            inner: Arc::new(EngineInner {
                catalog: Atom::new(catalog),
                dialect: Atom::new(dialect),
                layouts: Atom::new(layouts),
                fallback: fallback_opt,
                key_bounds: kb_opt,
                ledger,
                spill,
                cache,
                simd: SimdTable::detect(self.max_simd),
                compiler,
                helpers: Box::new(HelperTable::new()),
                knobs: self.knobs,
                soft_spill_budget: self.soft_spill_budget,
                compile_threshold_ns: self.compile_threshold_ns,
                force_jit_multi_filter: self.force_jit_multi_filter,
                shadow: self.shadow,
                shadow_mismatches: AtomicU64::new(0),
                shadow_counter: AtomicU64::new(0),
            }),
        })
    }
}

impl Engine {
    /// Create a new [`EngineBuilder`].
    pub fn builder() -> EngineBuilder {
        EngineBuilder::new()
    }

    /// Create a per-worker, `!Send` [`Workspace`] holding reusable scratch buffers.
    pub fn workspace(&self) -> Workspace {
        Workspace {
            plan_scratch: Vec::with_capacity(1024),
            key_scratch: Vec::with_capacity(1024),
            scratch: Some(DriverScratch::default()),
            _not_send: PhantomData,
        }
    }

    /// Atomically replace the active [`Catalog`] snapshot (old cached plans miss cleanly).
    pub fn update_catalog(&self, catalog: Arc<dyn Catalog>) {
        self.inner.catalog.store(catalog);
    }

    /// Atomically replace the active [`LayoutRegistry`] snapshot.
    pub fn update_layouts(&self, layouts: Arc<LayoutRegistry>) {
        self.inner.layouts.store(layouts);
    }

    /// Atomically replace the active [`Dialect`] snapshot.
    pub fn update_dialect(&self, dialect: Arc<dyn Dialect>) {
        self.inner.dialect.store(dialect);
    }

    /// Prepare the canonical plan currently stored inside `workspace.plan_bytes()` with zero
    /// temporary heap allocations on warm cache hits.
    pub fn prepare_workspace(&self, workspace: &mut Workspace) -> Result<PreparedPlan> {
        let cat = self.inner.catalog.load();
        let lay = self.inner.layouts.load();
        let dia = self.inner.dialect.load();

        PlanKey::write_into(
            &mut workspace.key_scratch,
            cat.version(),
            lay.digest(),
            dia.digest(),
            &workspace.plan_scratch,
        );

        if let Some(rec) = self.inner.cache.lookup(&workspace.key_scratch) {
            return Ok(PreparedPlan {
                engine: Arc::clone(&self.inner),
                record: rec,
            });
        }

        self.prepare_miss(
            &workspace.plan_scratch,
            &workspace.key_scratch,
            &**cat,
            &**dia,
        )
    }

    /// Prepare a query plan from external canonical `plan_bytes`.
    pub fn prepare(&self, workspace: &mut Workspace, plan_bytes: &[u8]) -> Result<PreparedPlan> {
        let cat = self.inner.catalog.load();
        let lay = self.inner.layouts.load();
        let dia = self.inner.dialect.load();

        PlanKey::write_into(
            &mut workspace.key_scratch,
            cat.version(),
            lay.digest(),
            dia.digest(),
            plan_bytes,
        );

        if let Some(rec) = self.inner.cache.lookup(&workspace.key_scratch) {
            return Ok(PreparedPlan {
                engine: Arc::clone(&self.inner),
                record: rec,
            });
        }

        self.prepare_miss(plan_bytes, &workspace.key_scratch, &**cat, &**dia)
    }

    fn prepare_miss(
        &self,
        plan_bytes: &[u8],
        key_bytes: &[u8],
        cat: &dyn Catalog,
        dia: &dyn Dialect,
    ) -> Result<PreparedPlan> {
        let spec: PlanSpec = decode_plan(plan_bytes)?;
        let _typed = TypeChecker::check(&spec, cat, dia)?;
        let prog = Arc::new(PlanLowerer::lower(&spec, cat, dia)?);
        let mut bc_buf = Vec::new();
        prog.encode(&mut bc_buf)?;

        let key = PlanKey::from_bytes(key_bytes);
        let rec = Arc::new(PlanRecord::new(
            key,
            plan_bytes.to_vec().into_boxed_slice(),
            prog,
            bc_buf.len(),
        ));
        self.inner.cache.submit_add(Arc::clone(&rec));

        Ok(PreparedPlan {
            engine: Arc::clone(&self.inner),
            record: rec,
        })
    }

    /// Execute one bounded background job (index add, compile, disk write/verify, unmap release).
    /// Returns `true` if a job ran.
    pub fn run_job(&self) -> bool {
        let cat_ver = self.inner.catalog.load().version();
        let lay_dig = self.inner.layouts.load().digest();
        let dia_dig = self.inner.dialect.load().digest();
        self.inner
            .cache
            .run_job(self.inner.compiler.as_ref(), cat_ver, lay_dig, dia_dig)
    }

    /// Return a live metrics snapshot.
    pub fn metrics(&self) -> EngineMetricsSnapshot {
        EngineMetricsSnapshot {
            cache: self.inner.cache.metrics(),
            simd_tier: self.inner.simd.tier,
            load_mode: self.inner.cache.load_mode(),
            shadow_mismatches: self.inner.shadow_mismatches.load(Ordering::Relaxed),
        }
    }

    /// Human-readable reason describing how the active executable [`LoadMode`] was chosen.
    pub fn load_mode_reason(&self) -> &'static str {
        self.inner.cache.load_mode_reason()
    }
}

/// Worker-local scratch workspace (`!Send + !Sync`) reused across queries with zero sharing.
pub struct Workspace {
    plan_scratch: Vec<u8>,
    key_scratch: Vec<u8>,
    scratch: Option<DriverScratch>,
    _not_send: PhantomData<*mut ()>,
}

impl Workspace {
    /// Obtain a [`PlanBuilder`] writing canonical plan bytes directly into this workspace's
    /// scratch buffer, reusing its heap allocation.
    pub fn plan_builder(&mut self, param_types: &[DataType]) -> Result<PlanBuilder<'_>> {
        PlanBuilder::new(&mut self.plan_scratch, param_types)
    }

    /// Borrow the most recently built canonical plan bytes.
    pub fn plan_bytes(&self) -> &[u8] {
        &self.plan_scratch
    }
}

/// Reusable handle to a lowered and (optionally) natively compiled plan.
#[derive(Clone)]
pub struct PreparedPlan {
    engine: Arc<EngineInner>,
    record: Arc<PlanRecord>,
}

impl PreparedPlan {
    /// Returns `true` when this plan already has native machine code loaded in its slot.
    pub fn has_native_code(&self) -> bool {
        self.record.native_slot.load().is_some()
    }

    /// Access the underlying bytecode program.
    pub fn program(&self) -> &Arc<BytecodeProgram> {
        &self.record.program
    }

    /// Begin executing this plan with borrowed `params` and worker-owned `workspace` scratch buffers,
    /// enabling zero-allocation warm 1-row hot hits when paired with [`QueryRun::recycle_into`].
    pub fn start_in_workspace(
        &mut self,
        workspace: &mut Workspace,
        params: &[ParamValue<'_>],
    ) -> Result<QueryRun> {
        let scratch = workspace.scratch.take().unwrap_or_default();
        self.start_with_scratch(params, scratch)
    }

    /// Begin executing this plan with borrowed `params` (never copied).
    pub fn start(&mut self, workspace: &Workspace, params: &[ParamValue<'_>]) -> Result<QueryRun> {
        let _ = workspace;
        self.start_with_scratch(params, DriverScratch::default())
    }

    fn start_with_scratch(
        &mut self,
        params: &[ParamValue<'_>],
        scratch: DriverScratch,
    ) -> Result<QueryRun> {
        if !self.record.in_index.load(Ordering::Acquire) {
            if let Some(shared) = self.engine.cache.lookup(self.record.key.as_bytes()) {
                self.record = shared;
            } else {
                self.engine.cache.submit_add(Arc::clone(&self.record));
            }
        }

        let (native_hooks, held_kernel) = self.load_native_hooks();
        let dia = Arc::clone(&*self.engine.dialect.load());
        let lay = Arc::clone(&*self.engine.layouts.load());
        let fb = self.engine.fallback.load().map(|g| Arc::clone(&*g));
        let kb = self.engine.key_bounds.load().map(|g| Arc::clone(&*g));

        let mut shadow_rec = None;
        if let Some(shadow) = self.engine.shadow
            && shadow.sample_every > 0
            && held_kernel.is_some()
        {
            let seq = self.engine.shadow_counter.fetch_add(1, Ordering::Relaxed);
            if seq.is_multiple_of(shadow.sample_every) {
                let owned_params: Vec<ScalarValue> = params.iter().map(|p| p.to_owned()).collect();
                shadow_rec = Some(ShadowRecorder {
                    params: owned_params,
                    inputs: Vec::new(),
                    native_rows: Vec::new(),
                });
            }
        }

        let driver = PipelineDriver::new_with_scratch(
            Arc::clone(&self.record.program),
            params,
            dia,
            lay,
            fb,
            kb,
            Arc::clone(&self.engine.ledger),
            Arc::clone(&self.engine.spill),
            self.engine.simd,
            self.engine.knobs,
            native_hooks,
            self.engine.soft_spill_budget,
            scratch,
        )?;

        Ok(QueryRun {
            engine: Arc::clone(&self.engine),
            record: Arc::clone(&self.record),
            driver,
            _held_kernel: held_kernel,
            shadow: shadow_rec,
            finished: false,
        })
    }

    fn load_native_hooks(&self) -> (NativeHooks, Option<LoadedKernel>) {
        let Some(guard) = self.record.native_slot.load() else {
            return (NativeHooks::default(), None);
        };
        let kernel = (*guard).clone();
        drop(guard);
        match hooks_for_kernel(&self.engine, &self.record.program, &kernel) {
            Some(hooks) => (hooks, Some(kernel)),
            None => (NativeHooks::default(), None),
        }
    }
}

fn hooks_for_kernel(
    engine: &EngineInner,
    program: &BytecodeProgram,
    kernel: &LoadedKernel,
) -> Option<NativeHooks> {
    if let Some(comp) = &engine.compiler
        && !kernel.tag.matches(comp.tag())
    {
        return None;
    }
    let helpers_ptr = (&*engine.helpers as *const HelperTable).cast();
    let mut hooks = NativeHooks {
        helpers_ptr,
        ..NativeHooks::default()
    };
    let ptr = kernel.entry_ptr();
    unsafe {
        match kernel.class {
            KernelClass::MultiFilter => {
                hooks.multi_filter_op = infer_multi_filter_terms(program).map(|(op_idx, _)| op_idx);
                hooks.multi_filter = Some(core::mem::transmute::<
                    *const u8,
                    unsafe extern "C" fn(
                        *const core::ffi::c_void,
                        *const *const u8,
                        *const *const u64,
                        usize,
                        *const u64,
                        *mut u8,
                    ) -> i32,
                >(ptr));
            }
            KernelClass::LayoutDecode => {
                hooks.layout_decode = Some(core::mem::transmute::<
                    *const u8,
                    unsafe extern "C" fn(
                        *const core::ffi::c_void,
                        *const u8,
                        usize,
                        *mut i64,
                        *mut u8,
                    ) -> i32,
                >(ptr));
            }
            KernelClass::KeyHash => {
                hooks.key_hash = Some(core::mem::transmute::<
                    *const u8,
                    unsafe extern "C" fn(
                        *const core::ffi::c_void,
                        *const *const u8,
                        *const *const u64,
                        usize,
                        *mut u64,
                    ) -> i32,
                >(ptr));
            }
        }
    }
    Some(hooks)
}

#[derive(Clone)]
enum OwnedShadowInput {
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

struct ShadowRecorder {
    params: Vec<ScalarValue>,
    inputs: Vec<(Option<OwnedShadowInput>, usize)>,
    native_rows: Vec<Vec<ScalarValue>>,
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
pub struct QueryRun {
    engine: Arc<EngineInner>,
    record: Arc<PlanRecord>,
    driver: PipelineDriver,
    _held_kernel: Option<LoadedKernel>,
    shadow: Option<ShadowRecorder>,
    finished: bool,
}

impl QueryRun {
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
                } else if let Some(spec) =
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
}

fn infer_engine_compile_spec(
    engine: &EngineInner,
    program: &BytecodeProgram,
) -> Option<CompileSpec> {
    let is_avx512 = engine.simd.tier == SimdTier::Avx512;
    let spec = infer_compile_spec_for_program(program, is_avx512, engine.force_jit_multi_filter);
    if matches!(
        spec,
        Some(CompileSpec::MultiFilter(_) | CompileSpec::KeyHash(_))
    ) {
        return spec;
    }
    let layouts = engine.layouts.load();
    for pipe in &program.pipelines {
        if let PipelineSource::Scan {
            collection,
            projection,
            schema,
            ..
        } = &pipe.source
            && let Some(lspec) = layouts.get(LayoutId::CollectionValue(*collection))
            && let LayoutEncoding::TaggedPartList(hdr) = &lspec.encoding
            && !projection.is_empty()
            && schema[..projection.len()]
                .iter()
                .all(|t| *t == DataType::Int64)
        {
            let mut tags = Vec::with_capacity(projection.len());
            let mut ok = true;
            for fid in projection {
                if let Some(lf) = lspec.fields.iter().find(|f| f.field_id == *fid)
                    && lf.encoding == FieldEncoding::FixedI64Le
                {
                    tags.push(lf.wire_tag);
                } else {
                    ok = false;
                    break;
                }
            }
            if ok {
                return Some(CompileSpec::TaggedDecode(TaggedDecodeSpec {
                    magic: hdr.magic.clone(),
                    has_priority: hdr.has_priority,
                    has_name: hdr.has_name,
                    expected_tags: tags,
                }));
            }
        }
    }
    spec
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
