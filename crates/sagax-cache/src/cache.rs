//! One shared lock-free query cache (`HopscotchMap` + `ArrayQueue` jobs + `.sgax` segments).
//!
//! Workers ONLY call [`QueryCache::lookup`], [`QueryCache::submit_add`], and
//! [`QueryCache::request_compile`], touching memory only and never waiting.
//! All index writes, compiles, file I/O, mappings, and unmappings run inside [`QueryCache::run_job`].

use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use kovan_map::HopscotchMap;
use kovan_queue::array_queue::ArrayQueue;
use sagax_core::{DataType, JobNotifier, Ledger, Result};
use sagax_jit::compiler::{NativeFilterTerm, NativeKeyKind, NativeTermKind, TaggedDecodeSpec};
use sagax_jit::{
    CompiledKernel, ExecutableMapping, JitCompiler, LoadMode, probe_load_mode_with_reason,
};
use sagax_plan::{BinaryOp, PlanKey};
use sagax_vm::bytecode::{PipelineSink, PipelineSource, StageOp};
use sagax_vm::{BytecodeProgram, RegInst};

use crate::config::CacheConfig;
use crate::dissemination::{
    PlanArtifact, PlanDisseminationCallback, PlanEventKind, artifact_from_record,
    emit_imported_event, emit_record_event,
};
use crate::record::{LoadedKernel, MappingRelease, PlanRecord, SegmentMapping};
use crate::sgax_file::{FileOps, OsFileOps};
use crate::store::{RecoveredRecord, SegmentStore};

/// Compilation hint telling the background compiler which kernel shape to compile.
#[derive(Clone, Debug)]
pub enum CompileSpec {
    /// Compile a multi-part filter kernel (`Int64`, `Float64`, `Bool`, `StringView`).
    MultiFilter(Vec<NativeFilterTerm>),
    /// Compile a fixed-width row decode kernel.
    FixedDecode {
        /// Number of `i64` fields.
        num_fields: u16,
    },
    /// Compile a `TaggedPartList` varint+fixed-i64 decode kernel.
    TaggedDecode(TaggedDecodeSpec),
    /// Compile a multi-column key hash kernel.
    KeyHash(Vec<NativeKeyKind>),
}

/// Bounded job unit queued onto the cache's lock-free `ArrayQueue`.
#[derive(Debug)]
pub enum CacheJob {
    /// Insert a newly lowered record into the shared index (trimming coldest records first).
    AddRecord(Arc<PlanRecord>),
    /// Compile `record` to native machine code using `spec` (or lazily verify its persisted code).
    CompilePlan {
        /// Target plan record.
        record: Arc<PlanRecord>,
        /// Kernel specialization.
        spec: CompileSpec,
        /// Scheduling priority (higher = hotter plan, compiled earlier).
        priority: u64,
    },
    /// Verify and load a recovered record's on-disk code.
    VerifyDiskCode(Arc<PlanRecord>),
    /// Recompile a recovered record whose persisted `CodeTag` no longer matches this binary/CPU.
    RecompileStaleTag(Arc<PlanRecord>),
    /// Persist a compiled kernel into `.sgax` segments and publish `native_slot`.
    PersistAndLoad {
        /// Target plan record.
        record: Arc<PlanRecord>,
        /// Compiled kernel bytes + tag.
        kernel: CompiledKernel,
    },
}

/// Live atomic metrics snapshot of [`QueryCache`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheMetrics {
    /// Cache hits on `lookup`.
    pub hits: u64,
    /// Cache misses on `lookup`.
    pub misses: u64,
    /// Records currently in the shared index.
    pub index_len: usize,
    /// Approximate memory bytes occupied by indexed records.
    pub memory_bytes: u64,
    /// Disk bytes currently allocated (including retiring segments still mapped).
    pub disk_bytes: u64,
    /// Successful native compiles.
    pub compiles: u64,
    /// Native kernels discarded due to relocation/trap check or compiler error.
    pub compile_rejections: u64,
    /// Requests dropped because the bounded job queue was full.
    pub dropped_jobs: u64,
    /// Unrecognized non-`.sgax` files observed in the cache directory.
    pub stray_files: u64,
    /// Failed disk write batches.
    pub write_failures: u64,
    /// Resolved executable load mode.
    pub load_mode: u8,
    /// Sealed `.sgax` segments evicted due to `max_bytes`.
    pub evicted_segments: u64,
    /// Hot records carried forward across segment evictions.
    pub carried_over_records: u64,
    /// Disk code digests verified and loaded into executable memory.
    pub disk_verifications: u64,
    /// Recovered records queued for background recompilation due to `CodeTag` mismatch.
    pub stale_tag_recompiles: u64,
    /// Average compile latency (ns) per [`sagax_jit::KernelClass`] (`[LayoutDecode, MultiFilter, KeyHash]`).
    pub avg_compile_ns_by_class: [u64; 3],
    /// Diagnostic reason for resolved [`LoadMode`].
    pub load_mode_reason: &'static str,
}

/// Extract the first `Filter` stage's operator index and native terms if eligible.
pub fn infer_multi_filter_terms(program: &BytecodeProgram) -> Option<(u16, Vec<NativeFilterTerm>)> {
    for pipe in &program.pipelines {
        let src_schema = pipe.source.schema();
        for stage in &pipe.stages {
            if let StageOp::Filter {
                op_index,
                predicates,
            } = stage
            {
                if predicates.is_empty() || predicates.len() > 32 {
                    continue;
                }
                let mut terms = Vec::with_capacity(predicates.len());
                let mut eligible = true;
                for pred in predicates {
                    if let [RegInst::FusedColCmpParam { col, op, param, .. }] =
                        pred.insts.as_slice()
                        && let Some(kind) = src_schema.get(*col as usize).and_then(dtype_to_term)
                        && matches!(
                            op,
                            BinaryOp::Eq
                                | BinaryOp::StrictEq
                                | BinaryOp::Ne
                                | BinaryOp::StrictNe
                                | BinaryOp::Lt
                                | BinaryOp::Le
                                | BinaryOp::Gt
                                | BinaryOp::Ge
                        )
                    {
                        terms.push(NativeFilterTerm {
                            col_idx: *col,
                            op: *op,
                            param_idx: *param,
                            kind,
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

/// Choose the highest-value [`CompileSpec`] for `program` under the Phase 0 E5 ship policy.
pub fn infer_compile_spec_for_program(
    program: &BytecodeProgram,
    is_avx512: bool,
    force_jit_multi_filter: bool,
) -> Option<CompileSpec> {
    if let Some((_, terms)) = infer_multi_filter_terms(program) {
        let all_i64 = terms.iter().all(|t| t.kind == NativeTermKind::Int64);
        let ship_multi_filter = force_jit_multi_filter || !is_avx512 || !all_i64 || terms.len() > 4;
        if ship_multi_filter {
            return Some(CompileSpec::MultiFilter(terms));
        }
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
        if let PipelineSink::HashJoinBuild { right_keys, .. } = &pipe.sink
            && !right_keys.is_empty()
        {
            let kinds: Option<Vec<NativeKeyKind>> = right_keys
                .iter()
                .map(|e| dtype_to_key(&e.result_type))
                .collect();
            if let Some(k) = kinds {
                return Some(CompileSpec::KeyHash(k));
            }
        }
    }
    None
}

fn dtype_to_term(dt: &DataType) -> Option<NativeTermKind> {
    match dt {
        DataType::Int64 | DataType::Timestamp => Some(NativeTermKind::Int64),
        DataType::Float64 => Some(NativeTermKind::Float64),
        DataType::Bool => Some(NativeTermKind::Bool),
        DataType::String => Some(NativeTermKind::StringView),
        _ => None,
    }
}

fn dtype_to_key(dt: &DataType) -> Option<NativeKeyKind> {
    match dt {
        DataType::Int64 | DataType::Timestamp => Some(NativeKeyKind::Int64),
        DataType::Float64 => Some(NativeKeyKind::Float64),
        DataType::Bool => Some(NativeKeyKind::Bool),
        DataType::String => Some(NativeKeyKind::StringView),
        _ => None,
    }
}

/// Single shared query cache owned by an `Engine`.
pub struct QueryCache {
    config: CacheConfig,
    index: HopscotchMap<PlanKey, Arc<PlanRecord>, rapidhash::fast::GlobalState>,
    jobs: ArrayQueue<CacheJob>,
    compile_busy: AtomicBool,
    compile_heap: UnsafeCell<Vec<(u64, Arc<PlanRecord>, CompileSpec)>>,
    release_queue: Arc<ArrayQueue<MappingRelease>>,
    notifier: Arc<dyn JobNotifier>,
    ledger: Arc<dyn Ledger>,
    store_busy: AtomicBool,
    store: UnsafeCell<Option<SegmentStore>>,
    load_mode: LoadMode,
    load_mode_reason: &'static str,
    memory_used: AtomicU64,
    disk_allocated: Arc<AtomicU64>,
    hits: AtomicU64,
    misses: AtomicU64,
    compiles: AtomicU64,
    compile_rejections: AtomicU64,
    dropped_jobs: AtomicU64,
    write_failures: AtomicU64,
    disk_verifications: AtomicU64,
    stale_tag_recompiles: AtomicU64,
    compile_ns_sum: [AtomicU64; 3],
    compile_ns_cnt: [AtomicU64; 3],
    evicted_segments_snap: AtomicU64,
    carried_over_snap: AtomicU64,
    stray_files: u64,
    tick: AtomicU64,
    pending_recovery: ArrayQueue<RecoveredRecord>,
    dissemination: Option<Arc<dyn PlanDisseminationCallback>>,
}

// SAFETY: Workers only touch wait-free `index.get`, lock-free `ArrayQueue`, and atomics.
// `store` is accessed ONLY while holding `store_busy` via `compare_exchange(false, true, ...)`;
// `compile_heap` is accessed ONLY while holding `compile_busy` via `compare_exchange`.
unsafe impl Send for QueryCache {}
unsafe impl Sync for QueryCache {}

impl QueryCache {
    /// Build a [`QueryCache`] from `config`, acquiring any directory lock and probing load mode.
    pub fn open(
        config: CacheConfig,
        ledger: Arc<dyn Ledger>,
        notifier: Arc<dyn JobNotifier>,
        file_ops: Option<Arc<dyn FileOps>>,
    ) -> Result<Self> {
        Self::open_with_callback(config, ledger, notifier, file_ops, None)
    }

    /// Build a [`QueryCache`] with an optional PINC/network [`PlanDisseminationCallback`].
    pub fn open_with_callback(
        config: CacheConfig,
        ledger: Arc<dyn Ledger>,
        notifier: Arc<dyn JobNotifier>,
        file_ops: Option<Arc<dyn FileOps>>,
        dissemination: Option<Arc<dyn PlanDisseminationCallback>>,
    ) -> Result<Self> {
        let (probed_mode, probed_reason) = probe_load_mode_with_reason(config.dir.as_deref());
        let (resolved_mode, load_mode_reason) = match config.load_mode {
            Some(m) => (m, "explicitly overridden by CacheConfig"),
            None => (probed_mode, probed_reason),
        };
        let release_queue = Arc::new(ArrayQueue::new(1024));
        let disk_allocated = Arc::new(AtomicU64::new(0));
        let jobs = ArrayQueue::new(config.job_queue_cap);

        let (store, recovered, stray_files) = if config.dir.is_some() {
            let fops = file_ops.unwrap_or_else(|| Arc::new(OsFileOps));
            let (st, recs) = SegmentStore::open(
                config.clone(),
                fops,
                resolved_mode,
                Arc::clone(&release_queue),
                Arc::clone(&disk_allocated),
            )?;
            let stray = st.stray_files();
            (Some(st), recs, stray)
        } else {
            (None, Vec::new(), 0)
        };

        let pending_recovery = ArrayQueue::new(recovered.len().max(16));
        for r in recovered {
            let _ = pending_recovery.push(r);
        }

        Ok(Self {
            config,
            index: HopscotchMap::with_capacity_and_hasher(
                128,
                rapidhash::fast::GlobalState::default(),
            ),
            jobs,
            compile_busy: AtomicBool::new(false),
            compile_heap: UnsafeCell::new(Vec::new()),
            release_queue,
            notifier,
            ledger,
            store_busy: AtomicBool::new(false),
            store: UnsafeCell::new(store),
            load_mode: resolved_mode,
            load_mode_reason,
            memory_used: AtomicU64::new(0),
            disk_allocated,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            compiles: AtomicU64::new(0),
            compile_rejections: AtomicU64::new(0),
            dropped_jobs: AtomicU64::new(0),
            write_failures: AtomicU64::new(0),
            disk_verifications: AtomicU64::new(0),
            stale_tag_recompiles: AtomicU64::new(0),
            compile_ns_sum: [const { AtomicU64::new(0) }; 3],
            compile_ns_cnt: [const { AtomicU64::new(0) }; 3],
            evicted_segments_snap: AtomicU64::new(0),
            carried_over_snap: AtomicU64::new(0),
            stray_files,
            tick: AtomicU64::new(1),
            pending_recovery,
            dissemination,
        })
    }

    /// Return configured optional 32-byte integrity key.
    pub fn integrity_key(&self) -> Option<&[u8; 32]> {
        self.config.integrity_key.as_ref()
    }

    /// Snapshot indexed records meeting `min_exec_count` as portable [`PlanArtifact`] envelopes.
    pub fn export_records(&self, min_exec_count: u64, include_bytecode: bool) -> Vec<PlanArtifact> {
        let mut out = Vec::new();
        for entry in self.index.iter() {
            let rec = entry.1;
            if rec.use_count.load(Ordering::Relaxed) >= min_exec_count {
                out.push(artifact_from_record(
                    &rec,
                    include_bytecode,
                    self.config.integrity_key.as_ref(),
                ));
            }
        }
        out
    }

    /// Export a single cached record by [`PlanKey`] as a portable [`PlanArtifact`].
    pub fn export_record_by_key(
        &self,
        key: &PlanKey,
        include_bytecode: bool,
    ) -> Option<PlanArtifact> {
        let rec = self.index.get(key.as_bytes())?;
        Some(artifact_from_record(
            &rec,
            include_bytecode,
            self.config.integrity_key.as_ref(),
        ))
    }

    /// Emit `ImportedFromPeer` dissemination event when a remote/trusted plan enters the cache.
    pub fn notify_imported(&self, key: &PlanKey, plan_bytes: &[u8], program: &BytecodeProgram) {
        emit_imported_event(
            &self.dissemination,
            key,
            plan_bytes,
            program,
            self.config.integrity_key.as_ref(),
        );
    }

    fn emit_dissemination(&self, rec: &PlanRecord, kind: PlanEventKind, compile_ns: u64) {
        emit_record_event(
            &self.dissemination,
            rec,
            kind,
            compile_ns,
            self.config.integrity_key.as_ref(),
        );
    }

    /// Resolved executable loading mode.
    pub fn load_mode(&self) -> LoadMode {
        self.load_mode
    }

    /// Diagnostic explanation for why [`Self::load_mode`] was selected.
    pub fn load_mode_reason(&self) -> &'static str {
        self.load_mode_reason
    }

    /// Monotonic logical tick for coldest-record eviction.
    #[inline]
    pub fn next_tick(&self) -> u64 {
        self.tick.fetch_add(1, Ordering::Relaxed)
    }

    /// Wait-free, zero-allocation lookup by canonical key byte slice. Workers ONLY call this.
    #[inline]
    pub fn lookup(&self, key_bytes: &[u8]) -> Option<Arc<PlanRecord>> {
        match self.index.get(key_bytes) {
            Some(rec) => {
                self.hits.fetch_add(1, Ordering::Relaxed);
                Some(rec)
            }
            None => {
                self.misses.fetch_add(1, Ordering::Relaxed);
                None
            }
        }
    }

    /// Queue a newly lowered record to be inserted into the shared index by a job.
    pub fn submit_add(&self, record: Arc<PlanRecord>) -> bool {
        if self.jobs.push(CacheJob::AddRecord(record)).is_ok() {
            self.notifier.nudge();
            true
        } else {
            self.dropped_jobs.fetch_add(1, Ordering::Relaxed);
            false
        }
    }

    /// Request native compilation for `record` if no request is already in flight.
    pub fn request_compile(&self, record: Arc<PlanRecord>, spec: CompileSpec) -> bool {
        if self.load_mode == LoadMode::InterpreterOnly {
            return false;
        }
        if !record.try_claim_compile() {
            return false;
        }
        let priority = record
            .use_count
            .load(Ordering::Relaxed)
            .saturating_add(record.rows_processed.load(Ordering::Relaxed));
        if self
            .jobs
            .push(CacheJob::CompilePlan {
                record: Arc::clone(&record),
                spec,
                priority,
            })
            .is_ok()
        {
            self.notifier.nudge();
            true
        } else {
            record.release_compile_claim();
            self.dropped_jobs.fetch_add(1, Ordering::Relaxed);
            false
        }
    }

    /// Request asynchronous verification/mapping of an unverified on-disk kernel.
    pub fn request_verify_disk(&self, record: Arc<PlanRecord>) -> bool {
        if self.load_mode == LoadMode::InterpreterOnly {
            return false;
        }
        if self.jobs.push(CacheJob::VerifyDiskCode(record)).is_ok() {
            self.notifier.nudge();
            true
        } else {
            false
        }
    }

    /// Execute one bounded background unit of work (recovery, unmap release, index add, compile,
    /// or disk write). Returns `true` if work was performed.
    pub fn run_job(
        &self,
        compiler: Option<&JitCompiler>,
        expected_catalog_ver: u64,
        expected_layout_digest: sagax_core::Digest32,
        expected_dialect_digest: sagax_core::Digest32,
    ) -> bool {
        // 1. Drain any pending deferred unmap releases (no worker ever unmaps!).
        let mut drained_release = false;
        while let Some(rel) = self.release_queue.pop() {
            drained_release = true;
            if rel.ptr != 0 && rel.mapped_len > 0 {
                unsafe { ExecutableMapping::unmap_raw(rel.ptr as *mut u8, rel.mapped_len) };
            }
            if rel.copied_reserved_bytes > 0 {
                self.ledger.release(rel.copied_reserved_bytes);
            }
            if rel.disk_bytes_to_release > 0 {
                self.disk_allocated
                    .fetch_sub(rel.disk_bytes_to_release, Ordering::AcqRel);
            }
            if rel.segment_id > 0
                && self
                    .store_busy
                    .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
            {
                let store_opt = unsafe { &mut *self.store.get() };
                if let Some(st) = store_opt.as_mut() {
                    st.notify_mapping_released(rel.segment_id);
                }
                self.store_busy.store(false, Ordering::Release);
            }
        }
        if drained_release {
            return true;
        }

        // 2. Recover one startup `.sgax` record if any remain (newest-first).
        if let Some(recov) = self.pending_recovery.pop() {
            self.handle_recovered_record(
                recov,
                compiler,
                expected_catalog_ver,
                expected_layout_digest,
                expected_dialect_digest,
            );
            return true;
        }

        // 3. Pop queued jobs, prioritizing non-compile maintenance or hottest CompilePlan.
        if let Some(job) = self.jobs.pop() {
            match job {
                CacheJob::AddRecord(rec) => {
                    self.insert_with_memory_bound(Arc::clone(&rec));
                    if rec.in_index.load(Ordering::Acquire) {
                        self.emit_dissemination(&rec, PlanEventKind::Lowered, 0);
                    }
                }
                CacheJob::VerifyDiskCode(record) => {
                    self.handle_verify_disk(Arc::clone(&record), compiler);
                }
                CacheJob::RecompileStaleTag(record) => {
                    if let Some(spec) = infer_compile_spec_for_program(&record.program, true, false)
                    {
                        self.handle_compile_job(record, spec, compiler);
                    }
                }
                CacheJob::PersistAndLoad { record, kernel } => {
                    self.handle_persist_and_load(vec![(record, kernel)]);
                }
                CacheJob::CompilePlan {
                    record,
                    spec,
                    priority,
                } => {
                    self.run_prioritized_compile(priority, record, spec, compiler);
                }
            }
            return true;
        }

        // 4. Drain any buffered prioritized compile queued during earlier bursts.
        if self
            .compile_busy
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            let next = unsafe { (&mut *self.compile_heap.get()).pop() };
            self.compile_busy.store(false, Ordering::Release);
            if let Some((_, rec, spec)) = next {
                self.handle_compile_job(rec, spec, compiler);
                return true;
            }
        }

        false
    }

    fn run_prioritized_compile(
        &self,
        priority: u64,
        record: Arc<PlanRecord>,
        spec: CompileSpec,
        compiler: Option<&JitCompiler>,
    ) {
        if self
            .compile_busy
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            self.handle_compile_job(record, spec, compiler);
            return;
        }
        let heap = unsafe { &mut *self.compile_heap.get() };
        heap.push((priority, record, spec));
        // Pull up to 16 immediately queued CompilePlan jobs to compile the hottest first.
        for _ in 0..16 {
            let Some(next) = self.jobs.pop() else {
                break;
            };
            match next {
                CacheJob::CompilePlan {
                    record: r,
                    spec: s,
                    priority: p,
                } => heap.push((p, r, s)),
                other => {
                    let _ = self.jobs.push(other);
                    break;
                }
            }
        }
        heap.sort_by_key(|item| item.0);
        let hottest = heap.pop();
        self.compile_busy.store(false, Ordering::Release);

        if let Some((_, rec, sp)) = hottest {
            self.handle_compile_job(rec, sp, compiler);
        }
    }

    fn insert_with_memory_bound(&self, rec: Arc<PlanRecord>) {
        let need = rec.memory_bytes as u64;
        if need > self.config.max_memory {
            return;
        }
        while self.memory_used.load(Ordering::Acquire) + need > self.config.max_memory {
            let mut coldest: Option<(PlanKey, u64)> = None;
            for entry in self.index.iter() {
                let tick = entry.1.last_used_tick.load(Ordering::Relaxed);
                if coldest.as_ref().is_none_or(|(_, ct)| tick < *ct) {
                    coldest = Some((entry.0.clone(), tick));
                }
            }
            let Some((old_key, _)) = coldest else {
                break;
            };
            if !self.index.contains_key(old_key.as_bytes()) {
                continue;
            }
            if let Some(removed) = self.index.remove(old_key.as_bytes()) {
                removed.in_index.store(false, Ordering::Release);
                removed.native_slot.store_none();
                self.memory_used
                    .fetch_sub(removed.memory_bytes as u64, Ordering::AcqRel);
                self.ledger.release(removed.memory_bytes);
            } else {
                break;
            }
        }

        if self.index.contains_key(rec.key.as_bytes()) {
            return;
        }
        if self.ledger.try_reserve(rec.memory_bytes).is_err() {
            return;
        }
        if self
            .index
            .insert_if_absent(rec.key.clone(), Arc::clone(&rec))
            .is_none()
        {
            rec.in_index.store(true, Ordering::Release);
            self.memory_used.fetch_add(need, Ordering::AcqRel);
        } else {
            self.ledger.release(rec.memory_bytes);
        }
    }

    fn handle_recovered_record(
        &self,
        recov: RecoveredRecord,
        compiler: Option<&JitCompiler>,
        expected_cat: u64,
        expected_layout: sagax_core::Digest32,
        expected_dialect: sagax_core::Digest32,
    ) {
        let r = recov.record;
        if r.plan_key.catalog_version() != Some(expected_cat)
            || r.plan_key.layout_digest() != Some(expected_layout)
            || r.plan_key.dialect_digest() != Some(expected_dialect)
            || r.plan_key.bytecode_version() != Some(sagax_core::BYTECODE_VERSION)
        {
            return;
        }
        let Ok(program) = sagax_vm::BytecodeProgram::decode(&r.bytecode_bytes) else {
            return;
        };
        if sagax_vm::BytecodeVerifier::verify(&program).is_err() {
            return;
        }
        let seg_id = r.segment_id;
        let rec = Arc::new(PlanRecord::new(
            r.plan_key,
            r.plan_bytes.into_boxed_slice(),
            Arc::new(program),
            r.bytecode_bytes.len(),
        ));
        if self
            .store_busy
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            let store_opt = unsafe { &mut *self.store.get() };
            if let Some(st) = store_opt.as_mut() {
                st.register_recovered_record(seg_id, Arc::clone(&rec));
            }
            self.store_busy.store(false, Ordering::Release);
        }

        self.insert_with_memory_bound(Arc::clone(&rec));

        if let Some(loc) = recov.disk_loc {
            let tag_matches = compiler.is_some_and(|c| loc.code_tag.matches(c.tag()));
            if tag_matches {
                rec.disk_loc.store_some(loc);
                if self.config.warm_on_open {
                    let _ = self.jobs.push(CacheJob::VerifyDiskCode(rec));
                }
            } else if compiler.is_some() && self.load_mode != LoadMode::InterpreterOnly {
                self.stale_tag_recompiles.fetch_add(1, Ordering::Relaxed);
                let _ = self.jobs.push(CacheJob::RecompileStaleTag(rec));
            }
        }
    }

    fn handle_verify_disk(&self, record: Arc<PlanRecord>, compiler: Option<&JitCompiler>) {
        let Some(loc_guard) = record.disk_loc.load() else {
            return;
        };
        let loc = (*loc_guard).clone();
        drop(loc_guard);

        if let Some(comp) = compiler
            && !loc.code_tag.matches(comp.tag())
        {
            record.disk_loc.store_none();
            self.stale_tag_recompiles.fetch_add(1, Ordering::Relaxed);
            let _ = self.jobs.push(CacheJob::RecompileStaleTag(record));
            return;
        }
        if self
            .store_busy
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            let _ = self.jobs.push(CacheJob::VerifyDiskCode(record));
            return;
        }
        let res = {
            let store_opt = unsafe { &mut *self.store.get() };
            store_opt
                .as_mut()
                .map(|st| st.load_from_disk(&loc, &*self.ledger))
        };
        self.store_busy.store(false, Ordering::Release);
        match res {
            Some(Ok(loaded)) => {
                self.disk_verifications.fetch_add(1, Ordering::Relaxed);
                record.native_slot.store_some(loaded);
                self.emit_dissemination(&record, PlanEventKind::LoadedFromDisk, 0);
            }
            Some(Err(_)) => {
                // Disk code corrupted or missing: clear stale disk_loc cleanly.
                record.disk_loc.store_none();
            }
            None => {}
        }
    }

    fn handle_compile_job(
        &self,
        record: Arc<PlanRecord>,
        spec: CompileSpec,
        compiler: Option<&JitCompiler>,
    ) {
        if let Some(loc_guard) = record.disk_loc.load() {
            let loc = (*loc_guard).clone();
            drop(loc_guard);
            if compiler.is_some_and(|c| loc.code_tag.matches(c.tag())) {
                self.handle_verify_disk(Arc::clone(&record), compiler);
                if record.native_slot.load().is_some() {
                    return;
                }
            } else {
                record.disk_loc.store_none();
                self.stale_tag_recompiles.fetch_add(1, Ordering::Relaxed);
            }
        }

        let Some(comp) = compiler else {
            return;
        };

        let t0 = Instant::now();
        let compiled = match &spec {
            CompileSpec::MultiFilter(terms) => comp.compile_multi_filter(terms),
            CompileSpec::FixedDecode { num_fields } => comp.compile_fixed_decode(*num_fields),
            CompileSpec::TaggedDecode(tspec) => comp.compile_tagged_varint_decode(tspec),
            CompileSpec::KeyHash(kinds) => comp.compile_key_hash(kinds),
        };
        let elapsed_ns = t0.elapsed().as_nanos() as u64;
        let kernel = match compiled {
            Ok(k) => {
                self.compiles.fetch_add(1, Ordering::Relaxed);
                let c_idx = k.class as usize;
                self.compile_ns_sum[c_idx].fetch_add(elapsed_ns, Ordering::Relaxed);
                self.compile_ns_cnt[c_idx].fetch_add(1, Ordering::Relaxed);
                k
            }
            Err(_) => {
                self.compile_rejections.fetch_add(1, Ordering::Relaxed);
                return;
            }
        };

        if self.config.dir.is_some() {
            let mut batch = vec![(record, kernel)];
            // Batch any already-queued PersistAndLoad jobs into one segment fsync.
            while batch.len() < 16 {
                let Some(next) = self.jobs.pop() else {
                    break;
                };
                if let CacheJob::PersistAndLoad {
                    record: r,
                    kernel: k,
                } = next
                {
                    batch.push((r, k));
                } else {
                    let _ = self.jobs.push(next);
                    break;
                }
            }
            self.handle_persist_and_load(batch);
        } else {
            if self.load_mode != LoadMode::Copied {
                return;
            }
            let page = sagax_jit::loader::os_page_size() as usize;
            let aligned = ((kernel.code.len() + page - 1) & !(page - 1)).max(page);
            if self.ledger.try_reserve(aligned).is_err() {
                return;
            }
            if let Ok(map) = ExecutableMapping::from_copied_bytes_with_lock(
                &kernel.code,
                self.config.lock_memory,
            ) {
                let (ptr, mlen) = map.into_raw();
                let mapping = Arc::new(SegmentMapping::new_with_copied(
                    ptr,
                    mlen,
                    0,
                    aligned,
                    Arc::clone(&self.release_queue),
                ));
                let loaded = LoadedKernel {
                    mapping,
                    entry_offset: 0,
                    code_len: kernel.code.len(),
                    tag: kernel.tag,
                    class: kernel.class,
                };
                record.native_slot.store_some(loaded);
                self.emit_dissemination(&record, PlanEventKind::Compiled, elapsed_ns);
            } else {
                self.ledger.release(aligned);
            }
        }
    }

    fn handle_persist_and_load(&self, mut batch: Vec<(Arc<PlanRecord>, CompiledKernel)>) {
        if batch.is_empty() {
            return;
        }
        if self
            .store_busy
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            for (record, kernel) in batch.drain(..) {
                let _ = self.jobs.push(CacheJob::PersistAndLoad { record, kernel });
            }
            return;
        }
        let (res, evicted_now, carried_now) = {
            let store_opt = unsafe { &mut *self.store.get() };
            match store_opt.as_mut() {
                Some(st) => {
                    let live_fn = |k: &[u8]| self.index.contains_key(k);
                    let r = st.write_batch(&batch, &*self.ledger, &live_fn);
                    (Some(r), st.evicted_segments(), st.carried_over_records())
                }
                None => (None, 0, 0),
            }
        };
        self.evicted_segments_snap
            .store(evicted_now, Ordering::Relaxed);
        self.carried_over_snap.store(carried_now, Ordering::Relaxed);
        self.store_busy.store(false, Ordering::Release);

        match res {
            Some(Ok(loaded_list)) => {
                for (r, lk) in loaded_list {
                    r.native_slot.store_some(lk);
                    self.emit_dissemination(&r, PlanEventKind::Compiled, 0);
                }
            }
            Some(Err(_)) | None => {
                self.write_failures.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Return current atomic metrics snapshot.
    pub fn metrics(&self) -> CacheMetrics {
        let mut avg = [0u64; 3];
        for i in 0..3 {
            let cnt = self.compile_ns_cnt[i].load(Ordering::Relaxed);
            if let Some(a) = self.compile_ns_sum[i]
                .load(Ordering::Relaxed)
                .checked_div(cnt)
            {
                avg[i] = a;
            }
        }
        CacheMetrics {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            index_len: self.index.len(),
            memory_bytes: self.memory_used.load(Ordering::Relaxed),
            disk_bytes: self.disk_allocated.load(Ordering::Relaxed),
            compiles: self.compiles.load(Ordering::Relaxed),
            compile_rejections: self.compile_rejections.load(Ordering::Relaxed),
            dropped_jobs: self.dropped_jobs.load(Ordering::Relaxed),
            stray_files: self.stray_files,
            write_failures: self.write_failures.load(Ordering::Relaxed),
            load_mode: self.load_mode as u8,
            evicted_segments: self.evicted_segments_snap.load(Ordering::Relaxed),
            carried_over_records: self.carried_over_snap.load(Ordering::Relaxed),
            disk_verifications: self.disk_verifications.load(Ordering::Relaxed),
            stale_tag_recompiles: self.stale_tag_recompiles.load(Ordering::Relaxed),
            avg_compile_ns_by_class: avg,
            load_mode_reason: self.load_mode_reason,
        }
    }
}

impl Drop for QueryCache {
    fn drop(&mut self) {
        self.index.clear();
        kovan::flush_pending();
        while let Some(rel) = self.release_queue.pop() {
            if rel.ptr != 0 && rel.mapped_len > 0 {
                unsafe { ExecutableMapping::unmap_raw(rel.ptr as *mut u8, rel.mapped_len) };
            }
            if rel.copied_reserved_bytes > 0 {
                self.ledger.release(rel.copied_reserved_bytes);
            }
            if rel.disk_bytes_to_release > 0 {
                self.disk_allocated
                    .fetch_sub(rel.disk_bytes_to_release, Ordering::AcqRel);
            }
            if rel.segment_id > 0 {
                let store_opt = unsafe { &mut *self.store.get() };
                if let Some(st) = store_opt.as_mut() {
                    st.notify_mapping_released(rel.segment_id);
                }
            }
        }
    }
}
