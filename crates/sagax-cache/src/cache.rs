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
use sagax_core::{Dialect, JobNotifier, Ledger, Result, SimdTier, counter_hz, cycles};
use sagax_data::LayoutRegistry;
use sagax_jit::{
    CompiledKernel, ExecutableMapping, JitCompiler, KernelClass, LoadMode,
    probe_load_mode_with_reason,
};
use sagax_plan::PlanKey;
use sagax_vm::BytecodeProgram;

use crate::config::CacheConfig;
use crate::dissemination::{
    PlanArtifact, PlanDisseminationCallback, PlanEventKind, artifact_from_record,
    emit_imported_event, emit_record_event,
};
use crate::gate::{Gate, infer_multi_filter_terms, infer_tagged_decode, select_native};
use crate::record::{LoadedKernel, MappingRelease, PlanRecord, RecordPins, SegmentMapping};
use crate::sgax_file::{FileOps, OsFileOps};
use crate::store::{RecoveredRecord, SegmentStore};

/// Bounded job unit queued onto the cache's lock-free `ArrayQueue`.
#[derive(Debug)]
pub enum CacheJob {
    /// Insert a newly lowered record into the shared index (trimming coldest records first).
    AddRecord(Arc<PlanRecord>),
    /// Compile `record` to native machine code for the stages of its native plan (or lazily verify
    /// its persisted code).
    CompilePlan {
        /// Target plan record.
        record: Arc<PlanRecord>,
        /// Scheduling priority (higher = hotter plan, compiled earlier).
        priority: u64,
    },
    /// Verify and load a recovered record's on-disk code.
    VerifyDiskCode(Arc<PlanRecord>),
    /// Recompile a recovered record whose persisted `CodeTag` no longer matches this binary/CPU.
    RecompileStaleTag(Arc<PlanRecord>),
    /// Drop the records whose pinned dialect or layout snapshot is no longer the current one.
    EvictStalePins,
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
    /// Average compile latency (ns) per [`sagax_jit::KernelClass`] (indexed by class byte).
    pub avg_compile_ns_by_class: [u64; KernelClass::COUNT],
    /// Diagnostic reason for resolved [`LoadMode`].
    pub load_mode_reason: &'static str,
}

/// Single shared query cache owned by an `Engine`.
pub struct QueryCache {
    config: CacheConfig,
    index: HopscotchMap<PlanKey, Arc<PlanRecord>, rapidhash::fast::GlobalState>,
    jobs: ArrayQueue<CacheJob>,
    compile_busy: AtomicBool,
    compile_heap: UnsafeCell<Vec<(u64, Arc<PlanRecord>)>>,
    release_queue: Arc<ArrayQueue<MappingRelease>>,
    notifier: Arc<dyn JobNotifier>,
    ledger: Arc<dyn Ledger>,
    store_busy: AtomicBool,
    store: UnsafeCell<Option<SegmentStore>>,
    load_mode: LoadMode,
    load_mode_reason: &'static str,
    native_tier: SimdTier,
    force_multi_filter: bool,
    memory_used: AtomicU64,
    disk_allocated: Arc<AtomicU64>,
    compiles: AtomicU64,
    compile_rejections: AtomicU64,
    dropped_jobs: AtomicU64,
    write_failures: AtomicU64,
    disk_verifications: AtomicU64,
    stale_tag_recompiles: AtomicU64,
    compile_ns_sum: [AtomicU64; KernelClass::COUNT],
    compile_ns_cnt: [AtomicU64; KernelClass::COUNT],
    evicted_segments_snap: AtomicU64,
    carried_over_snap: AtomicU64,
    stray_files: u64,
    epoch: AtomicU64,
    /// Start of the cache's clock: jobs read time against it.
    started: Instant,
    /// Nanoseconds and cycle-counter cycles jobs have spent, each summed over every job since
    /// start; their ratio turns a cycle count into time on a target whose counter has no stated
    /// frequency.
    job_ns: AtomicU64,
    job_cycles: AtomicU64,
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

        let (store, stray_files) = if config.dir.is_some() {
            let fops = file_ops.unwrap_or_else(|| Arc::new(OsFileOps));
            let st = SegmentStore::open(
                config.clone(),
                fops,
                resolved_mode,
                Arc::clone(&release_queue),
                Arc::clone(&disk_allocated),
            )?;
            let stray = st.stray_files();
            (Some(st), stray)
        } else {
            (None, 0)
        };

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
            native_tier: SimdTier::Avx512,
            force_multi_filter: false,
            memory_used: AtomicU64::new(0),
            disk_allocated,
            compiles: AtomicU64::new(0),
            compile_rejections: AtomicU64::new(0),
            dropped_jobs: AtomicU64::new(0),
            write_failures: AtomicU64::new(0),
            disk_verifications: AtomicU64::new(0),
            stale_tag_recompiles: AtomicU64::new(0),
            compile_ns_sum: [const { AtomicU64::new(0) }; KernelClass::COUNT],
            compile_ns_cnt: [const { AtomicU64::new(0) }; KernelClass::COUNT],
            evicted_segments_snap: AtomicU64::new(0),
            carried_over_snap: AtomicU64::new(0),
            stray_files,
            epoch: AtomicU64::new(1),
            started: Instant::now(),
            job_ns: AtomicU64::new(0),
            job_cycles: AtomicU64::new(0),
            dissemination,
        })
    }

    /// Select native stages for the CPU tier `tier`, and for every eligible multi-part filter when
    /// `force_multi_filter` is set. A cache that is not told selects as the widest tier does, the
    /// tier [`crate::gate`] measures on first.
    #[must_use]
    pub fn with_native_tier(mut self, tier: SimdTier, force_multi_filter: bool) -> Self {
        self.native_tier = tier;
        self.force_multi_filter = force_multi_filter;
        self
    }

    /// Give `rec` its native plan, once, before any job or worker reserves the record's memory:
    /// the one place the gate is read, so every reservation and release of a record counts the
    /// same bytes.
    fn select_native_plan(&self, rec: &PlanRecord) {
        if rec.native_plan().is_none() {
            let gate = Gate::for_tier(self.native_tier, self.force_multi_filter);
            rec.set_native_plan(select_native(
                &rec.program,
                &rec.pins().layouts,
                self.native_tier,
                &gate,
            ));
        }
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
            if rec.counts.use_count.load(Ordering::Relaxed) >= min_exec_count {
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

    /// The logical epoch for coldest-record eviction. Each job that does work advances it, and a
    /// worker only reads it: it stores the value into its record when a query finishes.
    #[inline]
    pub fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::Relaxed)
    }

    /// Wait-free, zero-allocation lookup by canonical key byte slice. Workers ONLY call this, and
    /// it writes no counter (a host counts its own hits and misses); the returned handle is one
    /// more reference to the record.
    #[inline]
    pub fn lookup(&self, key_bytes: &[u8]) -> Option<Arc<PlanRecord>> {
        self.index.get(key_bytes)
    }

    /// Synchronously coalesce concurrent misses onto one canonical [`PlanRecord`] in `index`
    /// so every worker thread shares the same `compile_requested` / `native_slot` state immediately.
    pub fn register_or_get(&self, rec: Arc<PlanRecord>) -> Arc<PlanRecord> {
        if let Some(existing) = self.index.get(rec.key.as_bytes()) {
            return existing;
        }
        self.select_native_plan(&rec);
        let need = rec.memory_bytes() as u64;
        if need > self.config.max_memory {
            let _ = self.submit_add(Arc::clone(&rec));
            return rec;
        }
        if self.ledger.try_reserve(rec.memory_bytes()).is_err() {
            let _ = self.submit_add(Arc::clone(&rec));
            return rec;
        }
        match self
            .index
            .insert_if_absent(rec.key.clone(), Arc::clone(&rec))
        {
            None => {
                rec.in_index.store(true, Ordering::Release);
                self.memory_used.fetch_add(need, Ordering::AcqRel);
                let _ = self.submit_add(Arc::clone(&rec));
                rec
            }
            Some(existing) => {
                self.ledger.release(rec.memory_bytes());
                existing
            }
        }
    }

    /// Queue a newly lowered record to be inserted into the shared index by a job.
    pub fn submit_add(&self, record: Arc<PlanRecord>) -> bool {
        let queued = self.push_job(CacheJob::AddRecord(record));
        if queued {
            self.notifier.nudge();
        }
        queued
    }

    /// Request native compilation for `record` if no request is already in flight. A plan whose
    /// native plan is empty, or not selected yet, never asks.
    pub fn request_compile(&self, record: Arc<PlanRecord>) -> bool {
        if self.load_mode == LoadMode::InterpreterOnly {
            return false;
        }
        let record = self.index.get(record.key.as_bytes()).unwrap_or(record);
        if !record.has_native_plan() || record.native_slot.load().is_some() {
            return false;
        }
        if !record.try_claim_compile() {
            return false;
        }
        let priority = record
            .counts
            .use_count
            .load(Ordering::Relaxed)
            .saturating_add(record.counts.rows_processed.load(Ordering::Relaxed));
        let queued = self.push_job(CacheJob::CompilePlan { record, priority });
        if queued {
            self.notifier.nudge();
        }
        queued
    }

    /// Queue a pass that drops the indexed records pinned to a dialect or layout snapshot other
    /// than the current one, so a replaced snapshot is not kept alive by plans no key can reach.
    pub fn submit_evict_stale(&self) -> bool {
        let queued = self.push_job(CacheJob::EvictStalePins);
        if queued {
            self.notifier.nudge();
        }
        queued
    }

    /// Request asynchronous verification/mapping of an unverified on-disk kernel. At most one
    /// request is queued per record: later calls return `false` without cloning the handle.
    pub fn request_verify_disk(&self, record: &Arc<PlanRecord>) -> bool {
        if self.load_mode == LoadMode::InterpreterOnly || !record.try_claim_verify() {
            return false;
        }
        let queued = self.push_job(CacheJob::VerifyDiskCode(Arc::clone(record)));
        if queued {
            self.notifier.nudge();
        }
        queued
    }

    /// Execute one bounded background unit of work (recovery, unmap release, index add, compile,
    /// or disk write). Returns `true` if work was performed, and then advances the epoch.
    pub fn run_job(
        &self,
        compiler: Option<&JitCompiler>,
        expected_catalog_ver: u64,
        dialect: &Arc<dyn Dialect>,
        layouts: &Arc<LayoutRegistry>,
    ) -> bool {
        // Time is read here, in jobs, never on a worker's path.
        let (t0, c0) = (self.started.elapsed(), cycles());
        let ran = self.run_one_job(compiler, expected_catalog_ver, dialect, layouts);
        if ran {
            self.epoch.fetch_add(1, Ordering::Relaxed);
            let ns = u64::try_from(self.started.elapsed().saturating_sub(t0).as_nanos())
                .unwrap_or(u64::MAX);
            self.job_ns.fetch_add(ns, Ordering::Relaxed);
            self.job_cycles
                .fetch_add(cycles().saturating_sub(c0), Ordering::Relaxed);
        }
        ran
    }

    /// Nanoseconds for `cycles` counter cycles: the counter's stated frequency where the target
    /// has one (aarch64), else the ratio of the nanoseconds to the cycles jobs have summed.
    /// `None` until a job has run (a record enters the index only through one, so the first
    /// request is made after it) or where the target has no counter.
    pub fn cycles_to_ns(&self, cycles: u64) -> Option<u64> {
        let hz = counter_hz();
        let (num, den) = if hz != 0 {
            (1_000_000_000, u128::from(hz))
        } else {
            let job_cycles = self.job_cycles.load(Ordering::Relaxed);
            if job_cycles == 0 {
                return None;
            }
            (
                u128::from(self.job_ns.load(Ordering::Relaxed)),
                u128::from(job_cycles),
            )
        };
        Some(u64::try_from(u128::from(cycles) * num / den).unwrap_or(u64::MAX))
    }

    /// The nanoseconds the interpreter has spent on `record` across all its runs, from its sampled
    /// calls; `None` while it has none or the clock is not known yet.
    pub fn estimated_ns(&self, record: &PlanRecord) -> Option<u64> {
        self.cycles_to_ns(record.estimated_cycles()?)
    }

    fn run_one_job(
        &self,
        compiler: Option<&JitCompiler>,
        expected_catalog_ver: u64,
        dialect: &Arc<dyn Dialect>,
        layouts: &Arc<LayoutRegistry>,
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
        if let Some(recov) = self.next_recovered() {
            self.handle_recovered_record(recov, compiler, expected_catalog_ver, dialect, layouts);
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
                CacheJob::EvictStalePins => self.evict_stale_pins(dialect, layouts),
                CacheJob::VerifyDiskCode(record) => {
                    self.handle_verify_disk(Arc::clone(&record), compiler);
                }
                CacheJob::RecompileStaleTag(record) => {
                    self.handle_compile_job(record, compiler);
                }
                CacheJob::PersistAndLoad { record, kernel } => {
                    self.handle_persist_and_load(vec![(record, kernel)]);
                }
                CacheJob::CompilePlan { record, priority } => {
                    self.run_prioritized_compile(priority, record, compiler);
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
            if let Some((_, rec)) = next {
                self.handle_compile_job(rec, compiler);
                return true;
            }
        }

        false
    }

    fn run_prioritized_compile(
        &self,
        priority: u64,
        record: Arc<PlanRecord>,
        compiler: Option<&JitCompiler>,
    ) {
        if self
            .compile_busy
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            self.handle_compile_job(record, compiler);
            return;
        }
        let heap = unsafe { &mut *self.compile_heap.get() };
        heap.push((priority, record));
        // Pull up to 16 immediately queued CompilePlan jobs to compile the hottest first.
        for _ in 0..16 {
            let Some(next) = self.jobs.pop() else {
                break;
            };
            match next {
                CacheJob::CompilePlan {
                    record: r,
                    priority: p,
                } => heap.push((p, r)),
                other => {
                    self.push_job(other);
                    break;
                }
            }
        }
        heap.sort_by_key(|item| item.0);
        let hottest = heap.pop();
        self.compile_busy.store(false, Ordering::Release);

        if let Some((_, rec)) = hottest {
            self.handle_compile_job(rec, compiler);
        }
    }

    /// Take the record under `key` out of the index and release what it was charged.
    fn remove_indexed(&self, key: &PlanKey) -> bool {
        let Some(removed) = self.index.remove(key.as_bytes()) else {
            return false;
        };
        removed.in_index.store(false, Ordering::Release);
        removed.native_slot.store_none();
        self.memory_used
            .fetch_sub(removed.memory_bytes() as u64, Ordering::AcqRel);
        self.ledger.release(removed.memory_bytes());
        true
    }

    /// Drop the unheld records pinned to snapshots other than `dialect` and `layouts`. A record a
    /// plan handle holds stays: its handle keeps running on the snapshot it pinned.
    // vertexia: one pass over the index per update, bounded by the memory cap; a record held
    // by a handle during the pass stays until trimmed. Upgrade path: evict it when its handle drops.
    fn evict_stale_pins(&self, dialect: &Arc<dyn Dialect>, layouts: &Arc<LayoutRegistry>) {
        let (dialect, layouts) = (dialect.digest(), layouts.digest());
        let stale: Vec<PlanKey> = self
            .index
            .iter()
            .filter(|(_, rec)| {
                // The index's reference and the iterator's own copy are the two an unheld record has.
                Arc::strong_count(rec) == 2
                    && (rec.pins().dialect.digest() != dialect
                        || rec.pins().layouts.digest() != layouts)
            })
            .map(|(key, _)| key.clone())
            .collect();
        for key in &stale {
            self.remove_indexed(key);
        }
    }

    fn insert_with_memory_bound(&self, rec: Arc<PlanRecord>) {
        self.select_native_plan(&rec);
        let already_in_index = rec.in_index.load(Ordering::Acquire);
        let need = if already_in_index {
            0
        } else {
            rec.memory_bytes() as u64
        };
        if need > self.config.max_memory {
            return;
        }
        while self.memory_used.load(Ordering::Acquire) + need > self.config.max_memory {
            let mut coldest: Option<(PlanKey, u64)> = None;
            for entry in self.index.iter() {
                if already_in_index && entry.0.as_bytes() == rec.key.as_bytes() {
                    continue;
                }
                let tick = entry.1.counts.last_used_tick.load(Ordering::Relaxed);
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
            if !self.remove_indexed(&old_key) {
                break;
            }
        }

        if already_in_index || self.index.contains_key(rec.key.as_bytes()) {
            return;
        }
        if self.ledger.try_reserve(rec.memory_bytes()).is_err() {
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
            self.ledger.release(rec.memory_bytes());
        }
    }

    /// The next record recovery has to hand over, reading one segment when the last is used up.
    /// None when nothing remains or another job holds the store, which a later job retries.
    fn next_recovered(&self) -> Option<RecoveredRecord> {
        if self
            .store_busy
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return None;
        }
        let next = unsafe { &mut *self.store.get() }
            .as_mut()
            .and_then(SegmentStore::next_recovered);
        self.store_busy.store(false, Ordering::Release);
        next
    }

    fn handle_recovered_record(
        &self,
        recov: RecoveredRecord,
        compiler: Option<&JitCompiler>,
        expected_cat: u64,
        dialect: &Arc<dyn Dialect>,
        layouts: &Arc<LayoutRegistry>,
    ) {
        let r = recov.record;
        if r.plan_key.catalog_version() != Some(expected_cat)
            || r.plan_key.layout_digest() != Some(layouts.digest())
            || r.plan_key.dialect_digest() != Some(dialect.digest())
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
            RecordPins {
                dialect: Arc::clone(dialect),
                layouts: Arc::clone(layouts),
            },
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
                rec.disk_unchecked.store(true, Ordering::Release);
                if self.config.warm_on_open && rec.try_claim_verify() {
                    self.push_job(CacheJob::VerifyDiskCode(rec));
                }
            } else if compiler.is_some() && self.load_mode != LoadMode::InterpreterOnly {
                self.stale_tag_recompiles.fetch_add(1, Ordering::Relaxed);
                // The record had earned its code: a dropped request leaves it earned, so its next
                // run end asks again.
                rec.earned.store(true, Ordering::Release);
                if rec.try_claim_compile() {
                    self.push_job(CacheJob::RecompileStaleTag(rec));
                }
            }
        }
    }

    /// Push `job`, or when the queue is full drop it, count the drop and release the claim the job
    /// carried, so the plan or check it stood for is asked again by a later run instead of never.
    /// Every push into the job queue goes through here. Returns whether the job was queued.
    fn push_job(&self, job: CacheJob) -> bool {
        let Err(dropped) = self.jobs.push(job) else {
            return true;
        };
        self.dropped_jobs.fetch_add(1, Ordering::Relaxed);
        match dropped {
            CacheJob::VerifyDiskCode(record) => {
                record.verify_requested.store(false, Ordering::Release);
            }
            CacheJob::CompilePlan { record, .. }
            | CacheJob::RecompileStaleTag(record)
            | CacheJob::PersistAndLoad { record, .. } => record.release_compile_claim(),
            CacheJob::AddRecord(_) | CacheJob::EvictStalePins => {}
        }
        false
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
            record.clear_disk_loc();
            self.stale_tag_recompiles.fetch_add(1, Ordering::Relaxed);
            record.earned.store(true, Ordering::Release);
            if record.try_claim_compile() {
                self.push_job(CacheJob::RecompileStaleTag(record));
            }
            return;
        }
        if self
            .store_busy
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            self.push_job(CacheJob::VerifyDiskCode(record));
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
                record.publish_kernel(loaded);
                self.emit_dissemination(&record, PlanEventKind::LoadedFromDisk, 0);
            }
            Some(Err(_)) => {
                // Disk code corrupted or missing: clear stale disk_loc cleanly.
                record.clear_disk_loc();
            }
            None => {}
        }
    }

    fn handle_compile_job(&self, record: Arc<PlanRecord>, compiler: Option<&JitCompiler>) {
        let record = self.index.get(record.key.as_bytes()).unwrap_or(record);
        if record.native_slot.load().is_some() {
            return;
        }
        if let Some(loc_guard) = record.disk_loc.load() {
            let loc = (*loc_guard).clone();
            drop(loc_guard);
            if compiler.is_some_and(|c| loc.code_tag.matches(c.tag())) {
                self.handle_verify_disk(Arc::clone(&record), compiler);
                if record.native_slot.load().is_some() {
                    return;
                }
            } else {
                record.clear_disk_loc();
                self.stale_tag_recompiles.fetch_add(1, Ordering::Relaxed);
            }
        }

        let Some(comp) = compiler else {
            return;
        };
        // vertexia: one class per plan, the first of its stages the classes that shipped before
        // the gate can build; the generated classes join the same code blob when the entry table
        // is stored. Upgrade path: compile every stage of the plan into one blob.
        let Some(stage) = record.native_plan().and_then(|p| {
            p.entries
                .iter()
                .find(|s| matches!(s.class, KernelClass::MultiFilter | KernelClass::LayoutDecode))
        }) else {
            return;
        };
        if !record.try_start_compile() {
            return;
        }

        let t0 = Instant::now();
        let compiled = match stage.class {
            KernelClass::MultiFilter => infer_multi_filter_terms(&record.program)
                .map(|(_, terms)| comp.compile_multi_filter(&terms)),
            KernelClass::LayoutDecode => {
                infer_tagged_decode(&record.program, &record.pins().layouts)
                    .map(|spec| comp.compile_tagged_varint_decode(&spec))
            }
            _ => None,
        };
        let elapsed_ns = t0.elapsed().as_nanos() as u64;
        let kernel = match compiled {
            Some(Ok(k)) => {
                self.compiles.fetch_add(1, Ordering::Relaxed);
                let c_idx = k.class.index();
                self.compile_ns_sum[c_idx].fetch_add(elapsed_ns, Ordering::Relaxed);
                self.compile_ns_cnt[c_idx].fetch_add(1, Ordering::Relaxed);
                k
            }
            Some(Err(_)) | None => {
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
                    self.push_job(next);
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
                let loaded =
                    LoadedKernel::new(mapping, 0, kernel.code.len(), kernel.tag, kernel.class);
                record.publish_kernel(loaded);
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
                self.push_job(CacheJob::PersistAndLoad { record, kernel });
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
                    r.publish_kernel(lk);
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
        let mut avg = [0u64; KernelClass::COUNT];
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

#[cfg(test)]
mod tests {
    use sagax_core::{BYTECODE_VERSION, CappedLedger, Digest32, NoopNotifier, StandardDialect};
    use sagax_data::LayoutRegistry;
    use sagax_data::native::{NativePlan, NativeStage};
    use sagax_jit::{CodeTag, CompiledKernel, KernelClass};
    use sagax_plan::PlanKey;
    use sagax_vm::BytecodeProgram;

    use super::*;
    use crate::record::{DiskCodeLoc, RecordPins};

    fn record(key: &[u8]) -> Arc<PlanRecord> {
        let program = Arc::new(BytecodeProgram {
            version: BYTECODE_VERSION,
            param_types: Vec::new(),
            pipelines: Vec::new(),
            num_buffers: 0,
            num_join_tables: 0,
            num_nest_states: 0,
            num_set_states: 0,
            num_rf_states: 0,
            num_ops: 0,
            final_schema: Vec::new(),
        });
        Arc::new(PlanRecord::new(
            PlanKey::from_bytes(key),
            Box::new([]),
            program,
            0,
            RecordPins {
                dialect: Arc::new(StandardDialect::new()),
                layouts: Arc::new(LayoutRegistry::new()),
            },
        ))
    }

    #[test]
    fn a_dropped_verify_requeue_lets_a_later_run_ask_again() {
        let cache = QueryCache::open(
            CacheConfig::memory()
                .max_memory(1024 * 1024)
                .job_queue_cap(16)
                .build()
                .unwrap(),
            Arc::new(CappedLedger::new(1024 * 1024)),
            Arc::new(NoopNotifier),
            None,
        )
        .unwrap();
        let rec = record(b"verify");
        rec.disk_loc.store_some(DiskCodeLoc {
            segment_id: 1,
            code_offset: 0,
            code_len: 0,
            code_digest: Digest32([0; 32]),
            code_tag: CodeTag::current("", "", ""),
            kernel_class: KernelClass::LayoutDecode,
            verified: false,
        });
        assert!(rec.try_claim_verify());
        // Another job holds the store and the queue is full: the deferral cannot be queued.
        cache.store_busy.store(true, Ordering::Release);
        while cache
            .jobs
            .push(CacheJob::AddRecord(record(b"filler")))
            .is_ok()
        {}
        cache.handle_verify_disk(Arc::clone(&rec), None);
        assert_eq!(cache.dropped_jobs.load(Ordering::Relaxed), 1);
        assert!(
            rec.try_claim_verify(),
            "the dropped request must release its claim"
        );
    }

    fn small_cache() -> QueryCache {
        QueryCache::open(
            CacheConfig::memory()
                .max_memory(1024 * 1024)
                .job_queue_cap(16)
                .load_mode(LoadMode::Copied)
                .build()
                .unwrap(),
            Arc::new(CappedLedger::new(1024 * 1024)),
            Arc::new(NoopNotifier),
            None,
        )
        .unwrap()
    }

    fn fill(cache: &QueryCache) {
        while cache.jobs.push(CacheJob::EvictStalePins).is_ok() {}
    }

    fn drain(cache: &QueryCache) {
        while cache.jobs.pop().is_some() {}
    }

    fn one_stage_plan() -> NativePlan {
        NativePlan {
            entries: Box::new([NativeStage::new(0, KernelClass::MultiFilter)]),
        }
    }

    fn kernel() -> CompiledKernel {
        CompiledKernel {
            class: KernelClass::LayoutDecode,
            tag: CodeTag::current("", "", ""),
            code: Vec::new(),
        }
    }

    #[test]
    fn a_full_queue_counts_the_drop_of_every_request_and_a_later_run_asks_again() {
        let cache = small_cache();
        // A compile request.
        let rec = record(b"compile");
        rec.set_native_plan(one_stage_plan());
        fill(&cache);
        assert!(!cache.request_compile(Arc::clone(&rec)));
        assert_eq!(cache.dropped_jobs.load(Ordering::Relaxed), 1);
        drain(&cache);
        assert!(
            cache.request_compile(Arc::clone(&rec)),
            "a later run must be able to ask again"
        );
        drain(&cache);

        // A disk check.
        let rec = record(b"verify");
        fill(&cache);
        assert!(!cache.request_verify_disk(&rec));
        assert_eq!(cache.dropped_jobs.load(Ordering::Relaxed), 2);
        drain(&cache);
        assert!(cache.request_verify_disk(&rec));
        drain(&cache);

        // An add and a stale-pin pass.
        fill(&cache);
        assert!(!cache.submit_add(record(b"add")));
        assert!(!cache.submit_evict_stale());
        assert_eq!(cache.dropped_jobs.load(Ordering::Relaxed), 4);
    }

    #[test]
    fn a_dropped_stale_tag_recompile_or_persist_clears_the_claim_and_the_start() {
        let cache = small_cache();
        let rec = record(b"stale");
        assert!(rec.try_claim_compile() && rec.try_start_compile());
        fill(&cache);
        assert!(!cache.push_job(CacheJob::RecompileStaleTag(Arc::clone(&rec))));
        assert_eq!(cache.dropped_jobs.load(Ordering::Relaxed), 1);
        assert!(
            rec.try_claim_compile() && rec.try_start_compile(),
            "a dropped recompile must leave the plan free to ask and compile again"
        );
        assert!(!cache.push_job(CacheJob::PersistAndLoad {
            record: Arc::clone(&rec),
            kernel: kernel(),
        }));
        assert_eq!(cache.dropped_jobs.load(Ordering::Relaxed), 2);
        assert!(rec.try_claim_compile() && rec.try_start_compile());
    }

    #[test]
    fn a_persist_batch_that_cannot_be_requeued_is_counted_and_releases_its_claim() {
        let cache = small_cache();
        let rec = record(b"persist");
        assert!(rec.try_claim_compile() && rec.try_start_compile());
        // The store is busy and the queue is full: the batch goes back nowhere.
        cache.store_busy.store(true, Ordering::Release);
        fill(&cache);
        cache.handle_persist_and_load(vec![(Arc::clone(&rec), kernel())]);
        assert_eq!(cache.dropped_jobs.load(Ordering::Relaxed), 1);
        assert!(rec.try_claim_compile() && rec.try_start_compile());
    }

    #[test]
    fn the_estimate_scales_the_sampled_cycles_by_every_call_over_the_sampled_calls() {
        let cache = small_cache();
        let rec = record(b"estimate");
        assert_eq!(rec.estimated_cycles(), None, "no call sampled yet");
        assert_eq!(cache.estimated_ns(&rec), None);
        // Two runs: 10 calls with 2 timed at 300 cycles, then 6 calls with 1 timed at 100.
        let tick = cache.epoch();
        rec.record_run(
            10,
            0,
            SampleCounts {
                kernel_calls: 10,
                sampled_calls: 2,
                sampled_cycles: 300,
            },
            tick,
        );
        rec.record_run(
            6,
            0,
            SampleCounts {
                kernel_calls: 6,
                sampled_calls: 1,
                sampled_cycles: 100,
            },
            tick,
        );
        // 400 sampled cycles * 16 calls / 3 sampled calls.
        assert_eq!(rec.estimated_cycles(), Some(400 * 16 / 3));
        // The products overflow u64 and stay exact in u128.
        let big = record(b"big");
        big.record_run(
            1,
            0,
            SampleCounts {
                kernel_calls: u64::MAX,
                sampled_calls: u64::MAX,
                sampled_cycles: u64::MAX / 2,
            },
            tick,
        );
        assert_eq!(big.estimated_cycles(), Some(u64::MAX / 2));
    }

    #[test]
    fn cycles_become_nanoseconds_by_the_ratio_the_jobs_summed() {
        let cache = small_cache();
        if counter_hz() != 0 {
            // The counter states its frequency: no job ratio is read.
            assert_eq!(
                cache.cycles_to_ns(counter_hz()),
                Some(1_000_000_000),
                "one second of counter cycles"
            );
            return;
        }
        assert_eq!(cache.cycles_to_ns(1_000), None, "no job has run");
        cache.job_ns.store(500, Ordering::Relaxed);
        cache.job_cycles.store(1_000, Ordering::Relaxed);
        assert_eq!(cache.cycles_to_ns(4_000), Some(2_000));
    }

    #[test]
    fn a_job_that_ran_adds_its_time_and_cycles_to_the_sums() {
        let cache = small_cache();
        let (d, l) = (
            Arc::new(StandardDialect::new()) as Arc<dyn Dialect>,
            Arc::new(LayoutRegistry::new()),
        );
        assert!(!cache.run_job(None, 1, &d, &l), "no job queued");
        assert_eq!(cache.job_cycles.load(Ordering::Relaxed), 0);
        assert!(cache.push_job(CacheJob::AddRecord(record(b"timed"))));
        assert!(cache.run_job(None, 1, &d, &l));
        if cycles() != 0 {
            assert!(cache.job_cycles.load(Ordering::Relaxed) > 0);
        }
    }
}
