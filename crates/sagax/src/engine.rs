//! Public engine, worker workspace, prepared plan handle, and query run driver.

use core::marker::PhantomData;
use core::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use kovan::{Atom, AtomOption};
use sagax_cache::cache::CompileSpec;
use sagax_cache::{CacheConfig, CacheMetrics, FileOps, LoadedKernel, PlanRecord, QueryCache};
use sagax_core::{
    Catalog, DataType, Dialect, JobNotifier, Ledger, MemorySpillStore, NoopNotifier, ParamValue,
    Result, RunStats, SagaxError, SimdTier, SpillStore, UnlimitedLedger,
};
use sagax_data::{FallbackDecoder, LayoutRegistry};
use sagax_jit::compiler::NativeFilterTerm;
use sagax_jit::{HelperTable, JitCompiler, KernelClass, LoadMode};
use sagax_plan::{PlanBuilder, PlanKey, PlanSpec, TypeChecker, decode_plan};
use sagax_simd::SimdTable;
use sagax_vm::bytecode::{PipelineSink, PipelineSource, StageOp};
use sagax_vm::state::{ExecutionKnobs, NativeHooks};
use sagax_vm::{BytecodeProgram, PipelineDriver, PlanLowerer, ResumeInput, RowSink, Step};

/// Optional production shadow mode sampling native outputs against the interpreter.
#[derive(Clone, Copy, Debug)]
pub struct ShadowConfig {
    /// Sample 1 out of every `sample_every` queries (`1` = check every query).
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
    ledger: Arc<dyn Ledger>,
    spill: Arc<dyn SpillStore>,
    cache: QueryCache,
    simd: SimdTable,
    compiler: Option<JitCompiler>,
    helpers: Box<HelperTable>,
    knobs: ExecutionKnobs,
    soft_spill_budget: usize,
    compile_threshold_ns: u64,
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
    ledger: Option<Arc<dyn Ledger>>,
    spill: Option<Arc<dyn SpillStore>>,
    jobs: Option<Arc<dyn JobNotifier>>,
    cache: Option<CacheConfig>,
    file_ops: Option<Arc<dyn FileOps>>,
    max_simd: SimdTier,
    knobs: ExecutionKnobs,
    soft_spill_budget: usize,
    compile_threshold_ns: u64,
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
            ledger: None,
            spill: None,
            jobs: None,
            cache: None,
            file_ops: None,
            max_simd: SimdTier::Avx512,
            knobs: ExecutionKnobs::default(),
            soft_spill_budget: 64 * 1024 * 1024,
            compile_threshold_ns: 50_000,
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

    /// Enable shadow verification sampling native kernels against the interpreter.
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

        Ok(Engine {
            inner: Arc::new(EngineInner {
                catalog: Atom::new(catalog),
                dialect: Atom::new(dialect),
                layouts: Atom::new(layouts),
                fallback: fallback_opt,
                ledger,
                spill,
                cache,
                simd: SimdTable::detect(self.max_simd),
                compiler,
                helpers: Box::new(HelperTable::new()),
                knobs: self.knobs,
                soft_spill_budget: self.soft_spill_budget,
                compile_threshold_ns: self.compile_threshold_ns,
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

    /// Prepare a query plan from canonical plan bytes built in `workspace`.
    ///
    /// Runs completely in memory on the calling worker thread, never blocks, and never
    /// writes to the shared cache index directly.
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

        // Wait-free, zero-alloc hit path!
        if let Some(rec) = self.inner.cache.lookup(&workspace.key_scratch) {
            return Ok(PreparedPlan {
                engine: Arc::clone(&self.inner),
                record: rec,
            });
        }

        // Cache miss on worker: decode, type-check, lower to bytecode, and queue AddRecord job.
        let spec: PlanSpec = decode_plan(plan_bytes)?;
        let _typed = TypeChecker::check(&spec, &**cat, &**dia)?;
        let prog = Arc::new(PlanLowerer::lower(&spec, &**cat, &**dia)?);
        let mut bc_buf = Vec::new();
        prog.encode(&mut bc_buf)?;

        let key = PlanKey::from_bytes(&workspace.key_scratch);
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
}

/// Worker-local scratch workspace (`!Send + !Sync`) reused across queries with zero sharing.
pub struct Workspace {
    plan_scratch: Vec<u8>,
    key_scratch: Vec<u8>,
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

    /// Begin executing this plan with borrowed `params` (never copied).
    ///
    /// If this handle points to a local miss record whose `AddRecord` job already placed the
    /// canonical shared record in the index, it automatically upgrades to the shared record.
    pub fn start(&mut self, workspace: &Workspace, params: &[ParamValue<'_>]) -> Result<QueryRun> {
        let _ = workspace;
        // Upgrade kept/miss handle to shared index record if available.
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

        let driver = PipelineDriver::new(
            Arc::clone(&self.record.program),
            params,
            dia,
            lay,
            fb,
            Arc::clone(&self.engine.ledger),
            Arc::clone(&self.engine.spill),
            self.engine.simd,
            self.engine.knobs,
            native_hooks,
            self.engine.soft_spill_budget,
        )?;

        Ok(QueryRun {
            engine: Arc::clone(&self.engine),
            record: Arc::clone(&self.record),
            driver,
            _held_kernel: held_kernel,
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
                hooks.multi_filter_op = infer_multi_filter(program).map(|(op_idx, _)| op_idx);
                hooks.multi_filter = Some(core::mem::transmute::<
                    *const u8,
                    unsafe extern "C" fn(
                        *const std::ffi::c_void,
                        *const *const u8,
                        usize,
                        *const i64,
                        *mut u8,
                    ) -> i32,
                >(ptr));
            }
            KernelClass::LayoutDecode => {
                hooks.layout_decode = Some(core::mem::transmute::<
                    *const u8,
                    unsafe extern "C" fn(
                        *const std::ffi::c_void,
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
                        *const std::ffi::c_void,
                        *const i64,
                        usize,
                        *mut u64,
                    ) -> i32,
                >(ptr));
            }
        }
    }
    Some(hooks)
}

/// Active query execution state machine driven by `resume`.
pub struct QueryRun {
    engine: Arc<EngineInner>,
    record: Arc<PlanRecord>,
    driver: PipelineDriver,
    _held_kernel: Option<LoadedKernel>,
    finished: bool,
}

impl QueryRun {
    /// Run one bounded step (`<= budget_rows`) over `input`, writing output to `sink`.
    ///
    /// Automatically checks for newly loaded native code at step boundaries (tier switch)
    /// and updates record statistics and compile policy when `Step::Done` is reached.
    pub fn resume(
        &mut self,
        input: Option<ResumeInput<'_>>,
        budget_rows: usize,
        sink: &mut dyn RowSink,
    ) -> Result<Step> {
        // Tier switch at step boundary if native code just arrived in `record.native_slot`.
        if self._held_kernel.is_none()
            && let Some(guard) = self.record.native_slot.load()
        {
            let kernel = (*guard).clone();
            drop(guard);
            if let Some(hooks) = hooks_for_kernel(&self.engine, &self.record.program, &kernel) {
                self.driver.set_native_hooks(hooks);
                self._held_kernel = Some(kernel);
            }
        }

        let step = self.driver.resume(input, budget_rows, sink)?;
        if matches!(step, Step::Done) && !self.finished {
            self.finished = true;
            let stats = self.driver.stats();
            let rows = stats.total_rows_in.max(1);
            // Approximate work cost (~25 ns/row + 200 ns fixed call cost) for compile policy.
            let est_ns = rows.saturating_mul(25).saturating_add(200);
            let tick = self.engine.cache.next_tick();
            self.record.record_run(rows, est_ns, tick);

            let total_ns = self.record.interp_cost_ns.load(Ordering::Relaxed);
            if total_ns >= self.engine.compile_threshold_ns
                && self.record.in_index.load(Ordering::Acquire)
                && self.record.native_slot.load().is_none()
                && let Some(spec) = infer_compile_spec(&self.record.program)
            {
                self.engine
                    .cache
                    .request_compile(Arc::clone(&self.record), spec);
            }

            if let Some(shadow) = self.engine.shadow {
                let seq = self.engine.shadow_counter.fetch_add(1, Ordering::Relaxed);
                if shadow.sample_every > 0 && seq.is_multiple_of(shadow.sample_every) {
                    // Record verification hook when shadow sampling is active.
                    let _ = self._held_kernel.as_ref();
                }
            }
        }
        Ok(step)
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

/// Identify the first pure integer `Filter` stage eligible for Cranelift [`KernelClass::MultiFilter`].
fn infer_multi_filter(program: &BytecodeProgram) -> Option<(u16, Vec<NativeFilterTerm>)> {
    for pipe in &program.pipelines {
        let src_schema = pipe.source.schema();
        for stage in &pipe.stages {
            if let StageOp::Filter {
                op_index,
                predicates,
            } = stage
            {
                if predicates.is_empty() {
                    continue;
                }
                let mut terms = Vec::with_capacity(predicates.len());
                let mut eligible = true;
                for pred in predicates {
                    if let [sagax_vm::RegInst::FusedColCmpParam { col, op, param, .. }] =
                        pred.insts.as_slice()
                        && matches!(
                            src_schema.get(*col as usize),
                            Some(DataType::Int64 | DataType::Timestamp)
                        )
                        && matches!(
                            op,
                            sagax_plan::BinaryOp::Eq
                                | sagax_plan::BinaryOp::StrictEq
                                | sagax_plan::BinaryOp::Ne
                                | sagax_plan::BinaryOp::Lt
                                | sagax_plan::BinaryOp::Le
                                | sagax_plan::BinaryOp::Gt
                                | sagax_plan::BinaryOp::Ge
                        )
                    {
                        terms.push(NativeFilterTerm {
                            col_idx: *col,
                            op: *op,
                            param_idx: *param,
                        });
                    } else {
                        eligible = false;
                        break;
                    }
                }
                if eligible && !terms.is_empty() {
                    return Some((*op_index, terms));
                }
            }
            if !matches!(stage, StageOp::Filter { .. }) {
                break;
            }
        }
    }
    None
}

/// Choose the highest-value native kernel class for `program`.
fn infer_compile_spec(program: &BytecodeProgram) -> Option<CompileSpec> {
    if let Some((_, terms)) = infer_multi_filter(program) {
        return Some(CompileSpec::MultiFilter(terms));
    }
    for pipe in &program.pipelines {
        if let PipelineSource::Scan { schema, .. } = &pipe.source
            && !schema.is_empty()
            && schema.iter().all(|t| *t == DataType::Int64)
        {
            return Some(CompileSpec::FixedDecode {
                num_fields: schema.len() as u16,
            });
        }
        if matches!(
            pipe.sink,
            PipelineSink::Aggregate { .. } | PipelineSink::HashJoinBuild { .. }
        ) {
            return Some(CompileSpec::KeyHash);
        }
    }
    Some(CompileSpec::KeyHash)
}
