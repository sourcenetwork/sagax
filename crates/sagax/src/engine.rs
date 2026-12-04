//! Public engine, worker workspace, prepared plan handle, shadow verifier, and query run driver.

use core::marker::PhantomData;
use core::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use kovan::{Atom, AtomOption};
use sagax_cache::cache::infer_multi_filter_terms;
use sagax_cache::{
    CacheConfig, CacheMetrics, FileOps, FnPlanCallback, LoadedKernel, PlanDisseminationCallback,
    PlanEvent, PlanRecord, QueryCache,
};
use sagax_core::{
    Catalog, DataType, Dialect, JobNotifier, KeyBounds, Ledger, MemorySpillStore, NoopNotifier,
    ParamValue, Result, SagaxError, ScalarValue, SimdTier, SpillStore, UnlimitedLedger,
};
use sagax_data::{FallbackDecoder, LayoutRegistry};
use sagax_jit::{HelperTable, JitCompiler, KernelClass, LoadMode};
use sagax_plan::{PlanBuilder, PlanKey, PlanSpec, TypeChecker, decode_plan};
use sagax_simd::SimdTable;
use sagax_vm::state::{ExecutionKnobs, NativeHooks};
use sagax_vm::{BytecodeProgram, DriverScratch, PipelineDriver, PlanLowerer};

use crate::run::{QueryRun, ShadowRecorder};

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

pub(crate) struct EngineInner {
    pub(super) catalog: Atom<Arc<dyn Catalog>>,
    pub(super) dialect: Atom<Arc<dyn Dialect>>,
    pub(super) layouts: Atom<Arc<LayoutRegistry>>,
    pub(super) fallback: AtomOption<Arc<dyn FallbackDecoder>>,
    pub(crate) key_bounds: AtomOption<Arc<dyn KeyBounds>>,
    pub(crate) ledger: Arc<dyn Ledger>,
    pub(crate) spill: Arc<dyn SpillStore>,
    pub(super) cache: QueryCache,
    pub(super) simd: SimdTable,
    compiler: Option<JitCompiler>,
    helpers: Box<HelperTable>,
    pub(super) knobs: ExecutionKnobs,
    pub(crate) soft_spill_budget: usize,
    pub(crate) compile_threshold_ns: u64,
    pub(super) force_jit_multi_filter: bool,
    shadow: Option<ShadowConfig>,
    pub(crate) shadow_mismatches: AtomicU64,
    shadow_counter: AtomicU64,
}

/// Thread-safe (`Send + Sync`) query compilation and execution engine (one per database).
#[derive(Clone)]
pub struct Engine {
    pub(super) inner: Arc<EngineInner>,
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
    dissemination: Option<Arc<dyn PlanDisseminationCallback>>,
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
            dissemination: None,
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

    /// Register a background [`PlanDisseminationCallback`] (for PINC or cluster sharing).
    pub fn on_plan_event(mut self, cb: Arc<dyn PlanDisseminationCallback>) -> Self {
        self.dissemination = Some(cb);
        self
    }

    /// Register a closure callback invoked on background plan lifecycle events.
    pub fn on_plan_compiled<F: Fn(PlanEvent) + Send + Sync + 'static>(mut self, f: F) -> Self {
        self.dissemination = Some(Arc::new(FnPlanCallback(f)));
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

        let cache = QueryCache::open_with_callback(
            cache_cfg,
            Arc::clone(&ledger),
            jobs,
            self.file_ops,
            self.dissemination,
        )?;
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
            scratch: Some(Box::default()),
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
        let rec = self.inner.cache.register_or_get(rec);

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
    pub(super) scratch: Option<Box<DriverScratch>>,
    _not_send: PhantomData<*mut ()>,
}

impl Workspace {
    /// Allocate a standalone worker-local scratch workspace (`!Send + !Sync`) suitable
    /// for thread-local reuse without an [`Engine`] reference.
    pub fn new() -> Self {
        Self {
            plan_scratch: Vec::with_capacity(1024),
            key_scratch: Vec::with_capacity(1024),
            scratch: Some(Box::default()),
            _not_send: PhantomData,
        }
    }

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

impl Default for Workspace {
    fn default() -> Self {
        Self::new()
    }
}

/// Reusable handle to a lowered and (optionally) natively compiled plan.
#[derive(Clone)]
pub struct PreparedPlan {
    pub(super) engine: Arc<EngineInner>,
    pub(super) record: Arc<PlanRecord>,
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
    pub fn start_in_workspace<'p>(
        &mut self,
        workspace: &mut Workspace,
        params: &'p [ParamValue<'p>],
    ) -> Result<QueryRun<'p>> {
        let scratch = workspace.scratch.take().unwrap_or_default();
        self.start_with_scratch(params, scratch)
    }

    /// Begin executing this plan with borrowed `params` (never copied); they must outlive the run.
    pub fn start<'p>(
        &mut self,
        workspace: &Workspace,
        params: &'p [ParamValue<'p>],
    ) -> Result<QueryRun<'p>> {
        let _ = workspace;
        self.start_with_scratch(params, Box::default())
    }

    fn start_with_scratch<'p>(
        &mut self,
        params: &'p [ParamValue<'p>],
        scratch: Box<DriverScratch>,
    ) -> Result<QueryRun<'p>> {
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
                    expect_new: true,
                    last_id: None,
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

pub(crate) fn hooks_for_kernel(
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
                        *const [usize; 2],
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
