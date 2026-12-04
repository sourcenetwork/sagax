//! Public engine, worker workspace, prepared plan handle, shadow verifier, and query run driver.

use core::cell::Cell;
use core::marker::PhantomData;
use core::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use kovan::Atom;
use sagax_cache::{
    CacheConfig, CacheMetrics, FileOps, FnPlanCallback, LoadedKernel, PlanDisseminationCallback,
    PlanEvent, PlanRecord, QueryCache, RecordPins,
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
use sagax_vm::{BytecodeProgram, DriverEnv, DriverScratch, PipelineDriver, PlanLowerer};

use crate::run::{QueryRun, RunRecord, ShadowRecorder};
use crate::settled::SetOnce;

/// The methods a prepared and a kept plan share; each type supplies `parts` (its engine and
/// record).
macro_rules! plan_handle_api {
    () => {
        /// Returns `true` when this plan already has native machine code loaded in its slot.
        pub fn has_native_code(&self) -> bool {
            self.record.native_slot.load().is_some()
        }

        /// Access the underlying bytecode program.
        pub fn program(&self) -> &Arc<BytecodeProgram> {
            &self.record.program
        }

        /// Begin executing this plan with borrowed `params` and worker-owned `workspace` scratch
        /// buffers, enabling zero-allocation warm 1-row hot hits when paired with
        /// [`QueryRun::recycle_into`]. The run borrows this plan and its engine, so it clones none of their handles.
        pub fn start_in_workspace<'p>(
            &'p self,
            workspace: &mut Workspace,
            params: &'p [ParamValue<'p>],
        ) -> Result<QueryRun<'p>> {
            let scratch = workspace.scratch.take().unwrap_or_default();
            let (engine, record, settled) = self.parts();
            start_run(
                engine,
                record,
                settled,
                params,
                scratch,
                &workspace.shadow_seq,
            )
        }

        /// Begin executing this plan with borrowed `params` (never copied); they must outlive the
        /// run, and so must this plan.
        pub fn start<'p>(
            &'p self,
            workspace: &Workspace,
            params: &'p [ParamValue<'p>],
        ) -> Result<QueryRun<'p>> {
            let (engine, record, settled) = self.parts();
            start_run(
                engine,
                record,
                settled,
                params,
                Box::default(),
                &workspace.shadow_seq,
            )
        }

        /// Evaluate this prepared plan against a single [`sagax_data::RowEntry`] and return `true` if at least
        /// one output row is produced.
        ///
        /// Uses a zero-allocation worker-scratch fast path for `Scan -> Filter* -> Project* ->
        /// Emit` plans (reusing [`Workspace`] buffers without constructing a [`crate::QueryRun`])
        /// and falls back cleanly to a full run for complex or multi-pipeline plans.
        pub fn eval_single_doc(
            &self,
            workspace: &mut Workspace,
            params: &[ParamValue<'_>],
            entry: &sagax_data::RowEntry<'_>,
        ) -> Result<bool> {
            let (engine, record, settled) = self.parts();
            crate::single_doc::eval_single_doc(engine, record, settled, workspace, params, entry)
        }
    };
}

/// Optional production shadow mode sampling native outputs against the interpreter.
#[derive(Clone, Copy, Debug)]
pub struct ShadowConfig {
    /// Sample 1 out of every `sample_every` native queries (`1` = check every query). Each
    /// [`Workspace`] counts its own native runs, and a fresh workspace samples its first native
    /// run, so a host that makes short-lived workspaces shadows more than 1 in `sample_every`.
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
    pub(super) fallback: Option<Arc<dyn FallbackDecoder>>,
    pub(crate) key_bounds: Option<Arc<dyn KeyBounds>>,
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
        Ok(Engine {
            inner: Arc::new(EngineInner {
                catalog: Atom::new(catalog),
                dialect: Atom::new(dialect),
                layouts: Atom::new(layouts),
                fallback: self.fallback,
                key_bounds: self.key_bounds,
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
            hits: 0,
            misses: 0,
            shadow_seq: Cell::new(0),
            _not_send: PhantomData,
        }
    }

    /// Atomically replace the active [`Catalog`] snapshot (old cached plans miss cleanly).
    pub fn update_catalog(&self, catalog: Arc<dyn Catalog>) {
        self.inner.catalog.store(catalog);
    }

    /// Atomically replace the active [`LayoutRegistry`] snapshot.
    ///
    /// Plans prepared under the old snapshot are dropped from the cache by a background job, so
    /// the old snapshot is released once no handle holds one.
    pub fn update_layouts(&self, layouts: Arc<LayoutRegistry>) {
        self.inner.layouts.store(layouts);
        self.inner.cache.submit_evict_stale();
    }

    /// Atomically replace the active [`Dialect`] snapshot.
    ///
    /// Plans prepared under the old snapshot are dropped from the cache by a background job, so
    /// the old snapshot is released once no handle holds one.
    pub fn update_dialect(&self, dialect: Arc<dyn Dialect>) {
        self.inner.dialect.store(dialect);
        self.inner.cache.submit_evict_stale();
    }

    /// Prepare the canonical plan currently stored inside `workspace.plan_bytes()` with zero
    /// temporary heap allocations on warm cache hits. The handle borrows this engine.
    pub fn prepare_workspace(&self, workspace: &mut Workspace) -> Result<PreparedPlan<'_>> {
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
            workspace.hits += 1;
            return Ok(PreparedPlan {
                engine: self,
                record: rec,
                settled: SetOnce::new(),
            });
        }

        workspace.misses += 1;
        self.prepare_miss(
            &workspace.plan_scratch,
            &workspace.key_scratch,
            &**cat,
            &dia,
            &lay,
        )
    }

    /// Prepare a query plan from external canonical `plan_bytes`. The handle borrows this engine;
    /// [`PreparedPlan::keep`] makes an owned one.
    pub fn prepare(
        &self,
        workspace: &mut Workspace,
        plan_bytes: &[u8],
    ) -> Result<PreparedPlan<'_>> {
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
            workspace.hits += 1;
            return Ok(PreparedPlan {
                engine: self,
                record: rec,
                settled: SetOnce::new(),
            });
        }

        workspace.misses += 1;
        self.prepare_miss(plan_bytes, &workspace.key_scratch, &**cat, &dia, &lay)
    }

    pub(crate) fn prepare_miss(
        &self,
        plan_bytes: &[u8],
        key_bytes: &[u8],
        cat: &dyn Catalog,
        dialect: &Arc<dyn Dialect>,
        layouts: &Arc<LayoutRegistry>,
    ) -> Result<PreparedPlan<'_>> {
        let spec: PlanSpec = decode_plan(plan_bytes)?;
        let _typed = TypeChecker::check(&spec, cat, &**dialect)?;
        let prog = Arc::new(PlanLowerer::lower(&spec, cat, &**dialect)?);
        let mut bc_buf = Vec::new();
        prog.encode(&mut bc_buf)?;

        let key = PlanKey::from_bytes(key_bytes);
        let rec = Arc::new(PlanRecord::new(
            key,
            plan_bytes.to_vec().into_boxed_slice(),
            prog,
            bc_buf.len(),
            RecordPins {
                dialect: Arc::clone(dialect),
                layouts: Arc::clone(layouts),
            },
        ));
        let rec = self.inner.cache.register_or_get(rec);

        Ok(PreparedPlan {
            engine: self,
            record: rec,
            settled: SetOnce::new(),
        })
    }

    /// Execute one bounded background job (index add, compile, disk write/verify, unmap release).
    /// Returns `true` if a job ran.
    pub fn run_job(&self) -> bool {
        let cat_ver = self.inner.catalog.load().version();
        let lay = self.inner.layouts.load();
        let dia = self.inner.dialect.load();
        self.inner
            .cache
            .run_job(self.inner.compiler.as_ref(), cat_ver, &dia, &lay)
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

/// Plan lookups one [`Workspace`] made through `prepare`, counted on its worker so no shared
/// counter is written per query.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorkspaceMetrics {
    /// `prepare` calls that found their plan in the cache.
    pub hits: u64,
    /// `prepare` calls that lowered their plan because the cache had none.
    pub misses: u64,
}

/// Worker-local scratch workspace (`!Send + !Sync`) reused across queries with zero sharing.
pub struct Workspace {
    plan_scratch: Vec<u8>,
    key_scratch: Vec<u8>,
    pub(super) scratch: Option<Box<DriverScratch<'static>>>,
    hits: u64,
    misses: u64,
    /// Native runs this worker started, so shadow sampling writes no shared counter.
    pub(super) shadow_seq: Cell<u64>,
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
            hits: 0,
            misses: 0,
            shadow_seq: Cell::new(0),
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

    /// Plan lookups this workspace made since it was created. [`Engine::metrics`] does not count
    /// them: a host adds up its workspaces.
    pub fn metrics(&self) -> WorkspaceMetrics {
        WorkspaceMetrics {
            hits: self.hits,
            misses: self.misses,
        }
    }
}

impl Default for Workspace {
    fn default() -> Self {
        Self::new()
    }
}

/// Reusable handle to a lowered and (optionally) natively compiled plan. It borrows the
/// [`Engine`] that prepared it, so starting a run clones no engine handle; [`PreparedPlan::keep`]
/// makes an owned [`KeptPlan`] for a plan a host holds beyond that borrow.
///
/// A start costs nothing shared while the plan's record is in the index or the handle has settled
/// on one. A handle whose settled record was trimmed looks the plan up on each start and runs the
/// shared record through an owned reference on each start, or runs and queues its own record
/// when the index holds none; preparing the plan again gives a handle that borrows the shared record.
#[derive(Clone)]
pub struct PreparedPlan<'e> {
    pub(super) engine: &'e Engine,
    pub(super) record: Arc<PlanRecord>,
    /// The indexed record of an equal key that replaced `record`, set by the first start that
    /// finds one.
    pub(super) settled: SetOnce<PlanRecord>,
}

/// A plan a host keeps, for example a subscription: it owns its engine handle, so it outlives the
/// borrow that prepared it and may move to another thread. A start costs what it does on a
/// [`PreparedPlan`], in each state.
#[derive(Clone)]
pub struct KeptPlan {
    pub(super) engine: Engine,
    pub(super) record: Arc<PlanRecord>,
    pub(super) settled: SetOnce<PlanRecord>,
}

impl<'e> PreparedPlan<'e> {
    /// Turn this handle into an owned [`KeptPlan`] (one more reference to the engine, once).
    pub fn keep(self) -> KeptPlan {
        KeptPlan {
            engine: self.engine.clone(),
            record: self.record,
            settled: self.settled,
        }
    }

    /// The engine and record to run against.
    pub(super) fn parts(&self) -> (&EngineInner, &Arc<PlanRecord>, &SetOnce<PlanRecord>) {
        (&self.engine.inner, &self.record, &self.settled)
    }

    plan_handle_api!();
}

impl KeptPlan {
    pub(super) fn parts(&self) -> (&EngineInner, &Arc<PlanRecord>, &SetOnce<PlanRecord>) {
        (&self.engine.inner, &self.record, &self.settled)
    }

    plan_handle_api!();
}

/// The record a run reads, chosen once per start. A record in the index, the plan's or the
/// settled one, is lent from the handle: nothing is cloned or counted. A handle whose settled
/// record memory trim removed looks the key up on each start and runs the record it finds through
/// an owned reference, and queues its own record again when the index holds none; a handle with
/// no settled record stores the first indexed record it finds, and a start that finds another start
/// storing it owns the record it found for this run only, and one that finds it already stored
/// borrows the stored one.
pub(crate) fn run_record<'p>(
    engine: &EngineInner,
    record: &'p Arc<PlanRecord>,
    settled: &'p SetOnce<PlanRecord>,
) -> RunRecord<'p> {
    if record.in_index.load(Ordering::Acquire) {
        return RunRecord::Held(record);
    }
    let trimmed = match settled.get() {
        Some(indexed) if indexed.in_index.load(Ordering::Acquire) => {
            return RunRecord::Held(indexed);
        }
        Some(_) => true,
        None => false,
    };
    match engine.cache.lookup(record.key.as_bytes()) {
        Some(found) if trimmed => RunRecord::Owned(found),
        Some(found) => match settled.set(found) {
            Ok(stored) => RunRecord::Held(stored),
            Err(found) => RunRecord::Owned(found),
        },
        None => {
            engine.cache.submit_add(Arc::clone(record));
            RunRecord::Held(record)
        }
    }
}

/// A run's start on the plan's record, settled first.
pub(crate) fn start_run<'p>(
    engine: &'p EngineInner,
    record: &'p Arc<PlanRecord>,
    settled: &'p SetOnce<PlanRecord>,
    params: &'p [ParamValue<'p>],
    scratch: Box<DriverScratch<'static>>,
    shadow_seq: &Cell<u64>,
) -> Result<QueryRun<'p>> {
    begin_run(
        engine,
        run_record(engine, record, settled),
        params,
        scratch,
        shadow_seq,
    )
}

/// Count one native run in `seq` and say whether it is sampled: runs 0, `every`, 2 * `every`, and
/// so on of the counting [`Workspace`], so a fresh workspace samples its first native run.
pub(crate) fn take_shadow_sample(seq: &Cell<u64>, every: u64) -> bool {
    let n = seq.get();
    seq.set(n.wrapping_add(1));
    n.is_multiple_of(every)
}

/// A run's start on a settled record.
pub(crate) fn begin_run<'p>(
    engine: &'p EngineInner,
    record: RunRecord<'p>,
    params: &'p [ParamValue<'p>],
    scratch: Box<DriverScratch<'static>>,
    shadow_seq: &Cell<u64>,
) -> Result<QueryRun<'p>> {
    let (native_hooks, generation) = load_native_hooks(engine, record.get());

    let mut shadow_rec = None;
    if let Some(shadow) = engine.shadow
        && shadow.sample_every > 0
        && generation != 0
        && take_shadow_sample(shadow_seq, shadow.sample_every)
    {
        let owned_params: Vec<ScalarValue> = params.iter().map(|p| p.to_owned()).collect();
        shadow_rec = Some(ShadowRecorder {
            params: owned_params,
            inputs: Vec::new(),
            native_rows: Vec::new(),
            expect_new: true,
            last_id: None,
        });
    }

    let env = run_env_of(engine, &record);
    let driver = PipelineDriver::with_env(
        env,
        params,
        engine.simd,
        engine.knobs,
        native_hooks,
        engine.soft_spill_budget,
        scratch,
    )?;

    Ok(QueryRun {
        engine,
        record,
        driver,
        generation,
        shadow: shadow_rec,
        finished: false,
    })
}

/// The program and plugs a run reads: the held record's and the engine's own handles, not
/// clones, or one handle of its own to each for an owned record.
pub(crate) fn run_env_of<'e>(engine: &'e EngineInner, record: &RunRecord<'e>) -> DriverEnv<'e> {
    match *record {
        RunRecord::Held(held) => {
            let pins = held.pins();
            DriverEnv::borrowed(
                &held.program,
                &pins.dialect,
                &pins.layouts,
                engine.fallback.as_ref(),
                engine.key_bounds.as_ref(),
                &engine.ledger,
                &engine.spill,
            )
        }
        RunRecord::Owned(ref owned) => {
            let pins = owned.pins();
            // vertexia: also clones the engine's fallback, key bounds, ledger and spill, one count
            // up and down per part per start in this state; a DriverEnv that owns only the
            // record's parts and borrows the engine's removes it.
            DriverEnv::owned(
                Arc::clone(&owned.program),
                Arc::clone(&pins.dialect),
                Arc::clone(&pins.layouts),
                engine.fallback.clone(),
                engine.key_bounds.clone(),
                Arc::clone(&engine.ledger),
                Arc::clone(&engine.spill),
            )
        }
    }
}

/// The stage table of the code in `record`'s slot and the generation it was built from, or no
/// hooks and generation 0 when the slot is empty. The kernel is read under a guard and not kept.
fn load_native_hooks(engine: &EngineInner, record: &PlanRecord) -> (NativeHooks, u64) {
    match record.native_slot.load() {
        Some(kernel) => (hooks_for_kernel(engine, &kernel), kernel.generation),
        None => (NativeHooks::default(), 0),
    }
}

/// The hooks for `kernel`: its entry points, and the per-plan facts the cache derived when it
/// published the kernel. Nothing is derived or checked here, so a tier switch allocates nothing.
pub(crate) fn hooks_for_kernel(engine: &EngineInner, kernel: &LoadedKernel) -> NativeHooks {
    let helpers_ptr = (&*engine.helpers as *const HelperTable).cast();
    let mut hooks = NativeHooks {
        helpers_ptr,
        ..NativeHooks::default()
    };
    let ptr = kernel.entry_ptr();
    unsafe {
        match kernel.class {
            KernelClass::MultiFilter => {
                hooks.multi_filter_op = kernel.multi_filter_op;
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
            // These run through the stage table of a compiled plan, not through a hook.
            KernelClass::LayoutWalk | KernelClass::FilterLoop => {}
        }
    }
    hooks
}

#[cfg(test)]
mod tests {
    use super::*;
    use kovan_queue::array_queue::ArrayQueue;
    use sagax_cache::SegmentMapping;
    use sagax_core::{CODEGEN_EPOCH, MemoryCatalog, StandardDialect};

    fn empty_program() -> BytecodeProgram {
        BytecodeProgram {
            version: sagax_core::BYTECODE_VERSION,
            param_types: Vec::new(),
            pipelines: Vec::new(),
            num_buffers: 0,
            num_join_tables: 0,
            num_nest_states: 0,
            num_set_states: 0,
            num_rf_states: 0,
            num_ops: 0,
            final_schema: Vec::new(),
        }
    }

    #[test]
    fn kernel_stored_under_an_old_epoch_gets_no_hooks() {
        let dir = std::env::temp_dir().join(format!("sagax_hooks_epoch_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let cfg = CacheConfig::dir(&dir)
            .segment_size(32 * 1024)
            .max_bytes(4 * 32 * 1024)
            .max_memory(1024 * 1024)
            .build()
            .unwrap();
        let engine = Engine::builder()
            .catalog(Arc::new(MemoryCatalog::new(1)))
            .dialect(Arc::new(StandardDialect::new()))
            .cache(cfg)
            .build()
            .unwrap();
        if let Some(comp) = &engine.inner.compiler {
            static CODE: [u8; 16] = [0; 16];
            let mapping = Arc::new(SegmentMapping::new(
                CODE.as_ptr(),
                CODE.len(),
                0,
                Arc::new(ArrayQueue::new(4)),
            ));
            let current = LoadedKernel {
                mapping,
                entry_offset: 0,
                code_len: CODE.len(),
                tag: comp.tag().clone(),
                class: KernelClass::MultiFilter,
            };
            let program = empty_program();
            assert!(hooks_for_kernel(&engine.inner, &program, &current).is_some());

            let mut old = current.clone();
            old.tag.codegen_epoch = CODEGEN_EPOCH - 1;
            assert!(hooks_for_kernel(&engine.inner, &program, &old).is_none());
        }
        drop(engine);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
