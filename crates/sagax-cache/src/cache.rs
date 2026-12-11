//! One shared lock-free query cache (`HopscotchMap` + `ArrayQueue` jobs + `.sgax` segments).
//!
//! Workers ONLY call [`QueryCache::lookup`], [`QueryCache::submit_add`], and
//! [`QueryCache::request_compile`], touching memory only and never waiting.
//! All index writes, compiles, file I/O, mappings, and unmappings run inside [`QueryCache::run_job`].

use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

use kovan_map::HopscotchMap;
use kovan_queue::array_queue::ArrayQueue;
use sagax_core::{Dialect, JobNotifier, Ledger, Result, SagaxError, SimdTier, counter_hz, cycles};
use sagax_data::LayoutRegistry;
use sagax_jit::{
    ExecutableMapping, JitCompiler, KernelClass, LoadMode, StageShape, probe_load_mode_with_reason,
};
use sagax_plan::PlanKey;
use sagax_vm::BytecodeProgram;

use crate::config::CacheConfig;
use crate::dissemination::{
    PlanArtifact, PlanDisseminationCallback, PlanEventKind, artifact_from_record,
    emit_imported_event, emit_record_event,
};
use crate::gate::{COMPILE_NS_SEED, Gate, NativeEntry, StageInput, select_native, stage_inputs};
use crate::record::{
    LoadedKernel, MappingRelease, PlanCode, PlanRecord, RecordPins, SegmentMapping,
    entries_match_plan,
};
use crate::sgax_file::{FileOps, OsFileOps};
use crate::store::{RecoveredRecord, SegmentStore};
use sagax_data::native::NativePlan;

/// What a host reads to tell whether it runs the cache's jobs: queued work and the count of jobs
/// run. The cache starts no thread, so nothing runs unless the host calls for it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JobStatus {
    /// Jobs waiting in the job queue (adds, checks, persists), not counting compile requests.
    pub queued: usize,
    /// Compile requests waiting for a job to pick the hottest.
    pub compiles_waiting: usize,
    /// Jobs run since the cache opened.
    pub jobs_run: u64,
    /// Jobs and compile requests dropped because their queue was full.
    pub dropped: u64,
}

/// Bounded job unit queued onto the cache's lock-free `ArrayQueue`.
#[derive(Debug)]
pub enum CacheJob {
    /// Insert a newly lowered record into the shared index (trimming coldest records first).
    AddRecord(Arc<PlanRecord>),
    /// Verify and load a recovered record's on-disk code.
    VerifyDiskCode(Arc<PlanRecord>),
    /// Recompile a recovered record whose persisted `CodeTag` no longer matches this binary/CPU.
    RecompileStaleTag(Arc<PlanRecord>),
    /// Drop the records whose pinned dialect or layout snapshot is no longer the current one.
    EvictStalePins,
    /// Persist a compiled plan into `.sgax` segments and publish `native_slot`.
    PersistAndLoad {
        /// Target plan record.
        record: Arc<PlanRecord>,
        /// Compiled blob, its tag and its entry table.
        kernel: PlanCode,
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
    /// Requests dropped because a bounded queue was full.
    pub dropped_jobs: u64,
    /// Compiles that did not start because the ledger refused their working memory.
    pub compile_working_refusals: u64,
    /// Runs and calls left interpreted because the ledger refused the memory to load their
    /// native stages.
    pub native_load_refusals: u64,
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
    /// Recovered or checked records whose stored code was unusable and that were queued for a
    /// new compile: written by an older format, naming a class this build does not know, or built
    /// for stages the gate does not select today.
    pub unusable_code_recompiles: u64,
    /// Average compile latency (ns) per [`sagax_jit::KernelClass`] (indexed by class byte).
    pub avg_compile_ns_by_class: [u64; KernelClass::COUNT],
    /// Diagnostic reason for resolved [`LoadMode`].
    pub load_mode_reason: &'static str,
}

/// Peak working memory in bytes a compile reserves from the ledger per class, indexed by
/// [`KernelClass::index`]. Not measured yet: a class is charged nothing until its peak is
/// measured and recorded here, and [`QueryCache::with_compile_working_bytes`] sets the numbers a
/// host or a test knows better.
// vertexia: every class is charged 0, so the compiler's working memory is outside the ledger
// until each class's peak is measured. Upgrade path: record the measured peak per class here.
pub const COMPILE_WORKING_BYTES: [usize; KernelClass::COUNT] = [0; KernelClass::COUNT];

/// Releases the seeding claims of a record's plan when a compile job ends.
struct SeedingRelease<'a> {
    cache: &'a QueryCache,
    record: Arc<PlanRecord>,
}

impl Drop for SeedingRelease<'_> {
    fn drop(&mut self) {
        if let Some(plan) = self.record.native_plan() {
            self.cache.release_seeding(plan);
        }
    }
}

/// Bytes reserved from the ledger for one compile job, released when it drops.
struct WorkingReservation<'a> {
    ledger: &'a dyn Ledger,
    bytes: usize,
}

impl<'a> WorkingReservation<'a> {
    /// Reserve `bytes` (nothing for 0); an error when the ledger refuses.
    fn take(ledger: &'a dyn Ledger, bytes: usize) -> Result<Self> {
        if bytes > 0 {
            ledger.try_reserve(bytes)?;
        }
        Ok(Self { ledger, bytes })
    }
}

impl Drop for WorkingReservation<'_> {
    fn drop(&mut self) {
        if self.bytes > 0 {
            self.ledger.release(self.bytes);
        }
    }
}

/// Single shared query cache owned by an `Engine`.
pub struct QueryCache {
    config: CacheConfig,
    index: HopscotchMap<PlanKey, Arc<PlanRecord>, rapidhash::fast::GlobalState>,
    jobs: ArrayQueue<CacheJob>,
    /// Entries in `jobs`: the queue has no length of its own.
    jobs_len: AtomicUsize,
    compiles_len: AtomicUsize,
    /// Compile requests, answered hottest first by the estimate read when a job picks; a queue of
    /// their own so adds and checks never wait behind a scan of requests.
    compile_requests: ArrayQueue<Arc<PlanRecord>>,
    /// Jobs run since start; its parity is the turn that picks which queue a job tries first.
    jobs_run: AtomicU64,
    release_queue: Arc<ArrayQueue<MappingRelease>>,
    notifier: Arc<dyn JobNotifier>,
    ledger: Arc<dyn Ledger>,
    store_busy: AtomicBool,
    /// Set by [`QueryCache::close`]: the store is taken and the directory lock released.
    closed: AtomicBool,
    store: UnsafeCell<Option<SegmentStore>>,
    load_mode: LoadMode,
    load_mode_reason: &'static str,
    native_tier: SimdTier,
    force_multi_filter: bool,
    /// Gate entries that replace the tier's table, for a test or a bench that gates by hand.
    gate_entries: Option<&'static [NativeEntry]>,
    /// Working memory a compile job reserves from the ledger per class, in bytes.
    compile_working: [usize; KernelClass::COUNT],
    memory_used: AtomicU64,
    disk_allocated: Arc<AtomicU64>,
    compiles: AtomicU64,
    compile_rejections: AtomicU64,
    dropped_jobs: AtomicU64,
    compile_working_refusals: AtomicU64,
    native_load_refusals: AtomicU64,
    write_failures: AtomicU64,
    disk_verifications: AtomicU64,
    stale_tag_recompiles: AtomicU64,
    unusable_code_recompiles: AtomicU64,
    compile_ns_sum: [AtomicU64; KernelClass::COUNT],
    compile_ns_cnt: [AtomicU64; KernelClass::COUNT],
    /// A class with no average and no seed has one request in flight that starts its average.
    seeding: [AtomicBool; KernelClass::COUNT],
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

        let compile_requests = ArrayQueue::new(config.job_queue_cap);
        Ok(Self {
            config,
            index: HopscotchMap::with_capacity_and_hasher(
                128,
                rapidhash::fast::GlobalState::default(),
            ),
            jobs,
            jobs_len: AtomicUsize::new(0),
            compiles_len: AtomicUsize::new(0),
            compile_requests,
            jobs_run: AtomicU64::new(0),
            release_queue,
            notifier,
            ledger,
            store_busy: AtomicBool::new(false),
            closed: AtomicBool::new(false),
            store: UnsafeCell::new(store),
            load_mode: resolved_mode,
            load_mode_reason,
            native_tier: SimdTier::Avx512,
            force_multi_filter: false,
            gate_entries: None,
            compile_working: COMPILE_WORKING_BYTES,
            memory_used: AtomicU64::new(0),
            disk_allocated,
            compiles: AtomicU64::new(0),
            compile_rejections: AtomicU64::new(0),
            dropped_jobs: AtomicU64::new(0),
            compile_working_refusals: AtomicU64::new(0),
            native_load_refusals: AtomicU64::new(0),
            write_failures: AtomicU64::new(0),
            disk_verifications: AtomicU64::new(0),
            stale_tag_recompiles: AtomicU64::new(0),
            unusable_code_recompiles: AtomicU64::new(0),
            compile_ns_sum: [const { AtomicU64::new(0) }; KernelClass::COUNT],
            compile_ns_cnt: [const { AtomicU64::new(0) }; KernelClass::COUNT],
            seeding: [const { AtomicBool::new(false) }; KernelClass::COUNT],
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

    /// Select native stages from `entries` instead of the table of the tier, for a test or a bench
    /// that gates by hand.
    #[must_use]
    pub fn with_gate_entries(mut self, entries: &'static [NativeEntry]) -> Self {
        self.gate_entries = Some(entries);
        self
    }

    /// Set the working memory a compile job reserves from the ledger for each class of its plan,
    /// in bytes, indexed by [`KernelClass::index`]: the peak the compiler is measured to use.
    #[must_use]
    pub fn with_compile_working_bytes(mut self, bytes: [usize; KernelClass::COUNT]) -> Self {
        self.compile_working = bytes;
        self
    }

    /// Give `rec` its native plan, once, before any job or worker reserves the record's memory:
    /// the one place the gate is read, so every reservation and release of a record counts the
    /// same bytes.
    fn select_native_plan(&self, rec: &PlanRecord) {
        if rec.native_plan().is_none() {
            let gate = match self.gate_entries {
                Some(entries) => Gate {
                    entries,
                    force_multi_filter: self.force_multi_filter,
                },
                None => Gate::for_tier(self.native_tier, self.force_multi_filter),
            };
            rec.set_native_plan(select_native(
                &rec.program,
                &rec.pins().layouts,
                self.native_tier,
                &gate,
            ));
        }
    }

    /// Count a run or call that stayed interpreted because the ledger refused the memory of its
    /// native stage table.
    pub fn note_native_refusal(&self) {
        self.native_load_refusals.fetch_add(1, Ordering::Relaxed);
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
        let queued = self.push_compile_request(record);
        if queued {
            self.notifier.nudge();
        }
        queued
    }

    // The refused job comes back to the caller by value, as `ArrayQueue::push` returns it.
    #[allow(clippy::result_large_err)]
    fn enqueue_job(&self, job: CacheJob) -> core::result::Result<(), CacheJob> {
        // The count is added before the push and taken back on a refusal, so it never falls
        // below the queue's length however a pop interleaves with a push.
        self.jobs_len.fetch_add(1, Ordering::Relaxed);
        self.jobs.push(job).inspect_err(|_| {
            self.jobs_len.fetch_sub(1, Ordering::Relaxed);
        })
    }

    fn dequeue_job(&self) -> Option<CacheJob> {
        let job = self.jobs.pop()?;
        self.jobs_len.fetch_sub(1, Ordering::Relaxed);
        Some(job)
    }

    fn enqueue_compile(
        &self,
        record: Arc<PlanRecord>,
    ) -> core::result::Result<(), Arc<PlanRecord>> {
        // Added before the push, as for the job queue.
        self.compiles_len.fetch_add(1, Ordering::Relaxed);
        self.compile_requests.push(record).inspect_err(|_| {
            self.compiles_len.fetch_sub(1, Ordering::Relaxed);
        })
    }

    fn dequeue_compile(&self) -> Option<Arc<PlanRecord>> {
        let record = self.compile_requests.pop()?;
        self.compiles_len.fetch_sub(1, Ordering::Relaxed);
        Some(record)
    }

    /// Push a compile request, or when the queue is full count the drop and release the claim, so
    /// a later run of the plan asks again. Every push into the compile queue goes through here.
    fn push_compile_request(&self, record: Arc<PlanRecord>) -> bool {
        let Err(dropped) = self.enqueue_compile(record) else {
            return true;
        };
        self.dropped_jobs.fetch_add(1, Ordering::Relaxed);
        if let Some(plan) = dropped.native_plan() {
            self.release_seeding(plan);
        }
        dropped.release_compile_claim();
        false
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
            self.jobs_run.fetch_add(1, Ordering::Relaxed);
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

    /// The nanoseconds one compile of `plan` is expected to take: the sum over its entries of the
    /// average compile time of the entry's class, taken from the compiles this process has timed
    /// and, until a class has one, from its seed in [`COMPILE_NS_SEED`]. `None` when a class has
    /// neither: the plan's expected time is not known.
    pub fn expected_compile_ns(&self, plan: &NativePlan) -> Option<u64> {
        plan.entries.iter().try_fold(0u64, |total, stage| {
            let i = stage.class.index();
            let class_ns = self.compile_ns_sum[i]
                .load(Ordering::Relaxed)
                .checked_div(self.compile_ns_cnt[i].load(Ordering::Relaxed))
                .or(COMPILE_NS_SEED[i])?;
            Some(total.saturating_add(class_ns))
        })
    }

    /// Whether the interpreter time spent on `record` so far pays for compiling its plan: the
    /// plan has an entry, and its estimate is at least the expected compile time. A plan whose
    /// expected time is not known (its first compile in this process, no seed) asks without the
    /// test, which starts the class's average, but only the first request of each such class
    /// (claimed with a compare-exchange, released when that compile job ends or the request is
    /// not queued, see [`Self::release_seeding`]); a plan whose expected time is known but whose
    /// estimate is not (no call sampled yet, or no clock) does not ask.
    pub fn earns_compile(&self, record: &PlanRecord) -> bool {
        let Some(plan) = record.native_plan().filter(|p| !p.entries.is_empty()) else {
            return false;
        };
        match self.expected_compile_ns(plan) {
            None => {
                let mut first = false;
                for stage in plan
                    .entries
                    .iter()
                    .filter(|s| self.class_ns_unknown(s.class))
                {
                    first |= self.seeding[stage.class.index()]
                        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                        .is_ok();
                }
                first
            }
            Some(expected) => self.estimated_ns(record).is_some_and(|est| est >= expected),
        }
    }

    /// Whether `class` has neither a timed compile nor a seed.
    fn class_ns_unknown(&self, class: KernelClass) -> bool {
        let i = class.index();
        COMPILE_NS_SEED[i].is_none() && self.compile_ns_cnt[i].load(Ordering::Relaxed) == 0
    }

    /// Give back the seeding claims `plan` holds: its compile ended without an average, or the
    /// request that earned them was not queued, so the next request of the class may start it.
    pub fn release_seeding(&self, plan: &NativePlan) {
        for stage in plan.entries.iter() {
            self.seeding[stage.class.index()].store(false, Ordering::Release);
        }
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

        // 3. One queued job and one compile request, the queue tried first alternating by turn so
        // neither starves the other.
        let compile_first = self.jobs_run.load(Ordering::Relaxed) & 1 == 1;
        if compile_first && self.run_compile_request(compiler) {
            return true;
        }
        if let Some(job) = self.dequeue_job() {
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
            }
            return true;
        }
        !compile_first && self.run_compile_request(compiler)
    }

    /// Compile the hottest waiting request. Returns whether one was picked.
    fn run_compile_request(&self, compiler: Option<&JitCompiler>) -> bool {
        let Some(record) = self.pick_hottest() else {
            return false;
        };
        self.handle_compile_job(record, compiler);
        true
    }

    /// Take the waiting request with the largest estimate. The scan reads the queue's length,
    /// pops that many requests one at a time, keeps the one with the largest estimate read now
    /// and pushes every other back at once: it holds one request and allocates nothing. A
    /// push-back that finds the queue full releases that record's claim and counts a drop.
    fn pick_hottest(&self) -> Option<Arc<PlanRecord>> {
        let mut best: Option<(u64, Arc<PlanRecord>)> = None;
        let scan = self
            .compiles_len
            .load(Ordering::Relaxed)
            .min(self.compile_requests.capacity());
        for _ in 0..scan {
            let Some(record) = self.dequeue_compile() else {
                break;
            };
            // Cycles order as nanoseconds do (one clock), so no conversion is needed; a plan with no
            // sampled call orders last.
            let estimate = record.estimated_cycles().unwrap_or(0);
            match best.take() {
                Some((held, other)) if held >= estimate => {
                    self.push_compile_request(record);
                    best = Some((held, other));
                }
                Some((_, other)) => {
                    self.push_compile_request(other);
                    best = Some((estimate, record));
                }
                None => best = Some((estimate, record)),
            }
        }
        best.map(|(_, record)| record)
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
        let code_dropped = r.code_dropped;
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

        if code_dropped {
            // Written by an older format or naming a class this build does not know: the record
            // keeps its bytecode and earns its code again, newest first.
            self.drop_unusable_code(&rec, compiler);
        } else if let Some(loc) = recov.disk_loc {
            let tag_matches = compiler.is_some_and(|c| loc.code_tag.matches(c.tag()));
            let plan_matches = rec
                .native_plan()
                .is_some_and(|p| entries_match_plan(&loc.entries, p));
            if tag_matches && !plan_matches {
                self.drop_unusable_code(&rec, compiler);
            } else if tag_matches {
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

    /// A record whose stored code cannot run here: it had earned its compile, so it asks for one
    /// without the estimate test until its code is published. Counts the record, and queues the
    /// compile unless this build does not compile.
    fn drop_unusable_code(&self, rec: &Arc<PlanRecord>, compiler: Option<&JitCompiler>) {
        if compiler.is_none() || self.load_mode == LoadMode::InterpreterOnly {
            return;
        }
        self.unusable_code_recompiles
            .fetch_add(1, Ordering::Relaxed);
        rec.earned.store(true, Ordering::Release);
        if rec.try_claim_compile() {
            self.push_job(CacheJob::RecompileStaleTag(Arc::clone(rec)));
        }
    }

    /// Push `job`, or when the queue is full drop it, count the drop and release the claim the job
    /// carried, so the plan or check it stood for is asked again by a later run instead of never.
    /// Every push into the job queue goes through here. Returns whether the job was queued.
    fn push_job(&self, job: CacheJob) -> bool {
        let Err(dropped) = self.enqueue_job(job) else {
            return true;
        };
        self.dropped_jobs.fetch_add(1, Ordering::Relaxed);
        match dropped {
            CacheJob::VerifyDiskCode(record) => {
                record.verify_requested.store(false, Ordering::Release);
            }
            CacheJob::RecompileStaleTag(record) | CacheJob::PersistAndLoad { record, .. } => {
                record.release_compile_claim();
            }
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
        // Code compiled under another gate, tier cap or layout never loads: the stored table must
        // be the plan the gate selects now.
        self.select_native_plan(&record);
        if !record
            .native_plan()
            .is_some_and(|p| entries_match_plan(&loc.entries, p))
        {
            record.clear_disk_loc();
            self.drop_unusable_code(&record, compiler);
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
        // Whichever way the job ends, the classes it was seeding are free to be seeded again.
        let _seeding = SeedingRelease {
            cache: self,
            record: Arc::clone(&record),
        };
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
        let Some(plan) = record.native_plan().filter(|p| !p.entries.is_empty()) else {
            return;
        };
        if !record.try_start_compile() {
            return;
        }
        let Ok(inputs) = stage_inputs(&record.program, &record.pins().layouts, plan) else {
            self.compile_rejections.fetch_add(1, Ordering::Relaxed);
            return;
        };
        // The compiler's working memory is charged before it exists and released when this job
        // ends, whichever way it ends. A refusal is not a verdict on the plan: the claim goes
        // back, so a later run asks again.
        let working: usize = plan
            .entries
            .iter()
            .map(|s| self.compile_working[s.class.index()])
            .sum();
        let Ok(_working) = WorkingReservation::take(&*self.ledger, working) else {
            self.compile_working_refusals
                .fetch_add(1, Ordering::Relaxed);
            record.release_compile_claim();
            return;
        };

        let shapes: Vec<StageShape<'_>> = inputs.iter().map(StageInput::shape).collect();
        let t0 = Instant::now();
        let compiled = comp
            .compile_plan(plan, &shapes)
            .ok()
            .and_then(|c| PlanCode::from_compiled(plan, c));
        let elapsed_ns = t0.elapsed().as_nanos() as u64;
        let Some(kernel) = compiled else {
            self.compile_rejections.fetch_add(1, Ordering::Relaxed);
            return;
        };
        self.compiles.fetch_add(1, Ordering::Relaxed);
        // vertexia: the plan's compile time is split equally over its entries, so a class's
        // average is off when its stages differ in size. Upgrade path: time each function inside
        // the compiler and report it per entry.
        let share = elapsed_ns / kernel.entries.len().max(1) as u64;
        for e in kernel.entries.iter() {
            self.compile_ns_sum[e.class.index()].fetch_add(share, Ordering::Relaxed);
            self.compile_ns_cnt[e.class.index()].fetch_add(1, Ordering::Relaxed);
        }

        if self.config.dir.is_some() {
            let mut batch = vec![(record, kernel)];
            // Batch any already-queued PersistAndLoad jobs into one segment fsync.
            while batch.len() < 16 {
                let Some(next) = self.dequeue_job() else {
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
                    LoadedKernel::new(mapping, kernel.code.len(), kernel.tag, kernel.entries);
                record.publish_kernel(loaded);
                self.emit_dissemination(&record, PlanEventKind::Compiled, elapsed_ns);
            } else {
                self.ledger.release(aligned);
            }
        }
    }

    fn handle_persist_and_load(&self, mut batch: Vec<(Arc<PlanRecord>, PlanCode)>) {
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

    /// The queues' lengths, the jobs run and the requests dropped: read-only loads. A host that sees
    /// work queued while `jobs_run` does not move is not running jobs.
    pub fn job_status(&self) -> JobStatus {
        JobStatus {
            queued: self.jobs_len.load(Ordering::Relaxed),
            compiles_waiting: self.compiles_len.load(Ordering::Relaxed),
            jobs_run: self.jobs_run.load(Ordering::Relaxed),
            dropped: self.dropped_jobs.load(Ordering::Relaxed),
        }
    }

    /// Return current atomic metrics snapshot.
    pub fn metrics(&self) -> CacheMetrics {
        let mut avg = [0u64; KernelClass::COUNT];
        for (slot, (sum, cnt)) in avg
            .iter_mut()
            .zip(self.compile_ns_sum.iter().zip(&self.compile_ns_cnt))
        {
            *slot = sum
                .load(Ordering::Relaxed)
                .checked_div(cnt.load(Ordering::Relaxed))
                .unwrap_or(0);
        }
        CacheMetrics {
            index_len: self.index.len(),
            memory_bytes: self.memory_used.load(Ordering::Relaxed),
            disk_bytes: self.disk_allocated.load(Ordering::Relaxed),
            compiles: self.compiles.load(Ordering::Relaxed),
            compile_rejections: self.compile_rejections.load(Ordering::Relaxed),
            dropped_jobs: self.dropped_jobs.load(Ordering::Relaxed),
            compile_working_refusals: self.compile_working_refusals.load(Ordering::Relaxed),
            native_load_refusals: self.native_load_refusals.load(Ordering::Relaxed),
            stray_files: self.stray_files,
            write_failures: self.write_failures.load(Ordering::Relaxed),
            load_mode: self.load_mode as u8,
            evicted_segments: self.evicted_segments_snap.load(Ordering::Relaxed),
            carried_over_records: self.carried_over_snap.load(Ordering::Relaxed),
            disk_verifications: self.disk_verifications.load(Ordering::Relaxed),
            stale_tag_recompiles: self.stale_tag_recompiles.load(Ordering::Relaxed),
            unusable_code_recompiles: self.unusable_code_recompiles.load(Ordering::Relaxed),
            avg_compile_ns_by_class: avg,
            load_mode_reason: self.load_mode_reason,
        }
    }
}

impl QueryCache {
    /// Close the cache: release the `.sgax` directory lock and drop every mapping this cache still
    /// holds. After it returns the directory is unlocked, so another cache may open it in this
    /// process, and every later job, `prepare` or disk access on this cache is refused or does
    /// nothing. Closing again does nothing and succeeds.
    ///
    /// The store is taken under the same single-holder hand-off every other store access uses, so a
    /// job that holds it finishes first; the lock is an advisory `flock` on
    /// `<dir>/.sgax.lock`, released when the [`SegmentStore`]'s file closes, which happens here,
    /// synchronously.
    pub fn close(&self) -> Result<()> {
        self.store_busy
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .map_err(|_| {
                SagaxError::Protocol(
                    "cache is busy: a background job holds the segment store; retry the close"
                        .to_owned(),
                )
            })?;
        // SAFETY: this exchange is what proves this thread alone reaches the store: every other
        // access happens only while it holds `store_busy`, which we hold until the store is gone.
        let store = unsafe { (&mut *self.store.get()).take() };
        self.closed.store(true, Ordering::Release);
        self.index.clear();
        // Dropping the store releases its `DirLock`, and with it the directory: after this line the
        // lock is free for the next open, before `close` returns.
        drop(store);
        // The store is gone, so the queue's notifications reach nothing; the unmaps and ledger
        // releases are still owed and are made here rather than only at the engine's drop.
        self.drain_releases();
        kovan::flush_pending();
        self.store_busy.store(false, Ordering::Release);
        Ok(())
    }

    /// Whether [`close`](Self::close) has run: the directory lock is released and the cache is
    /// empty.
    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    /// Refuse work on a closed cache with [`SagaxError::CacheClosed`], so a host or a kept plan
    /// that outlived the close gets a typed error rather than a run against a released directory.
    pub fn ensure_open(&self) -> Result<()> {
        if self.is_closed() {
            return Err(SagaxError::CacheClosed);
        }
        Ok(())
    }

    /// Release every mapping and ledger byte the release queue still holds, notifying the store of
    /// each mapping as `SegmentStore::notify_mapping_released` asks.
    fn drain_releases(&self) {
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
    }
}

impl Drop for QueryCache {
    fn drop(&mut self) {
        self.index.clear();
        kovan::flush_pending();
        self.drain_releases();
    }
}

#[cfg(test)]
#[path = "cache_repair_tests.rs"]
mod repair_tests;

#[cfg(test)]
mod tests {
    use sagax_core::SampleCounts;
    use sagax_core::{BYTECODE_VERSION, CappedLedger, Digest32, NoopNotifier, StandardDialect};
    use sagax_data::LayoutRegistry;
    use sagax_data::native::{NativePlan, NativeStage};
    use sagax_jit::{CodeTag, KernelClass};
    use sagax_plan::PlanKey;
    use sagax_vm::BytecodeProgram;

    use super::*;
    use crate::record::{DiskCodeLoc, PlanCode, RecordPins};

    pub(super) fn record(key: &[u8]) -> Arc<PlanRecord> {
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

    /// A directory cache over a fresh path, and the path.
    fn dir_cache(tag: &str) -> (QueryCache, std::path::PathBuf) {
        let dir = std::env::temp_dir().join(format!(
            "sagax_cache_close_{tag}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let seg = 32 * 1024;
        let cache = QueryCache::open(
            CacheConfig::dir(&dir)
                .max_bytes(4 * seg as u64)
                .max_memory(1024 * 1024)
                .segment_size(seg)
                .build()
                .unwrap(),
            Arc::new(CappedLedger::new(1024 * 1024)),
            Arc::new(NoopNotifier),
            None,
        )
        .unwrap();
        (cache, dir)
    }

    #[test]
    fn close_releases_the_directory_lock_before_it_returns() {
        let (cache, dir) = dir_cache("lock");
        // While it is open the directory is locked: a second cache over it is refused.
        assert!(matches!(
            QueryCache::open(
                CacheConfig::dir(&dir)
                    .max_bytes(4 * 32 * 1024)
                    .max_memory(1024 * 1024)
                    .segment_size(32 * 1024)
                    .build()
                    .unwrap(),
                Arc::new(CappedLedger::new(1024 * 1024)),
                Arc::new(NoopNotifier),
                None,
            ),
            Err(SagaxError::DirectoryLocked(_))
        ));
        cache.close().unwrap();
        assert!(cache.is_closed());
        // No sleep, no retry: the next open, with the closed cache still alive, succeeds.
        let (again, _) = dir_cache("lock_again");
        again.close().unwrap();
        drop(cache);
        // And the closed cache released the directory it held, not the other one.
        let reopened = QueryCache::open(
            CacheConfig::dir(&dir)
                .max_bytes(4 * 32 * 1024)
                .max_memory(1024 * 1024)
                .segment_size(32 * 1024)
                .build()
                .unwrap(),
            Arc::new(CappedLedger::new(1024 * 1024)),
            Arc::new(NoopNotifier),
            None,
        );
        assert!(reopened.is_ok(), "the directory stayed locked after close");
        reopened.unwrap().close().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn close_is_idempotent_and_refuses_later_work() {
        let (cache, dir) = dir_cache("idem");
        cache.close().unwrap();
        cache.close().unwrap();
        assert!(cache.is_closed());
        assert!(matches!(cache.ensure_open(), Err(SagaxError::CacheClosed)));
        let dialect: Arc<dyn Dialect> = Arc::new(StandardDialect::default());
        assert!(!cache.run_job(None, 1, &dialect, &Arc::new(LayoutRegistry::new())));
        drop(cache);
        let _ = std::fs::remove_dir_all(&dir);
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
            entries: Box::new([]),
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

    pub(super) fn small_cache() -> QueryCache {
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

    pub(super) fn fill(cache: &QueryCache) {
        while cache.enqueue_job(CacheJob::EvictStalePins).is_ok() {}
    }

    fn drain(cache: &QueryCache) {
        while cache.dequeue_job().is_some() {}
    }

    /// Fill the compile queue with requests of records that hold no claim.
    pub(super) fn fill_compiles(cache: &QueryCache) {
        while cache.enqueue_compile(record(b"filler")).is_ok() {}
    }

    fn drain_compiles(cache: &QueryCache) {
        while cache.dequeue_compile().is_some() {}
    }

    pub(super) fn one_stage_plan() -> NativePlan {
        NativePlan {
            entries: Box::new([NativeStage::new(0, KernelClass::MultiFilter)]),
        }
    }

    fn kernel() -> PlanCode {
        PlanCode {
            tag: CodeTag::current("", "", ""),
            code: Vec::new(),
            entries: Box::new([]),
        }
    }

    #[test]
    fn a_full_queue_counts_the_drop_of_every_request_and_a_later_run_asks_again() {
        let cache = small_cache();
        // A compile request.
        let rec = record(b"compile");
        rec.set_native_plan(one_stage_plan());
        fill_compiles(&cache);
        assert!(!cache.request_compile(Arc::clone(&rec)));
        assert_eq!(cache.dropped_jobs.load(Ordering::Relaxed), 1);
        drain_compiles(&cache);
        assert!(
            cache.request_compile(Arc::clone(&rec)),
            "a later run must be able to ask again"
        );
        drain_compiles(&cache);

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
            SampleCounts {
                kernel_calls: 10,
                sampled_calls: 2,
                sampled_cycles: 300,
            },
            tick,
        );
        rec.record_run(
            6,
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

    /// A record with a one-stage plan that has run `cost` ns of interpreter time, requested.
    pub(super) fn requested(
        cache: &QueryCache,
        key: &[u8],
        cost: u64,
        use_count: u64,
    ) -> Arc<PlanRecord> {
        let rec = record(key);
        rec.set_native_plan(one_stage_plan());
        // One call, timed: its cycles are the plan's whole interpreter time.
        rec.counts.kernel_calls.store(1, Ordering::Relaxed);
        rec.counts.sampled_calls.store(1, Ordering::Relaxed);
        rec.counts.sampled_cycles.store(cost, Ordering::Relaxed);
        rec.counts.use_count.store(use_count, Ordering::Relaxed);
        assert!(rec.try_claim_compile());
        assert!(cache.push_compile_request(Arc::clone(&rec)));
        rec
    }

    /// One compile of `class` that took `ns`, as `handle_compile_job` records it.
    pub(super) fn timed_compile(cache: &QueryCache, class: KernelClass, ns: u64) {
        cache.compile_ns_sum[class.index()].fetch_add(ns, Ordering::Relaxed);
        cache.compile_ns_cnt[class.index()].fetch_add(1, Ordering::Relaxed);
    }

    /// Make `rec` look like a plan the interpreter has spent `ns` nanoseconds on, whatever the
    /// target's counter: one timed call, with the clock set to one nanosecond per cycle.
    pub(super) fn spent(cache: &QueryCache, rec: &PlanRecord, ns: u64) {
        let ratio = counter_hz() == 0;
        if ratio {
            cache.job_ns.store(1_000, Ordering::Relaxed);
            cache.job_cycles.store(1_000, Ordering::Relaxed);
        }
        let hz = counter_hz();
        let cycles = if ratio { ns } else { ns * hz / 1_000_000_000 };
        rec.counts.kernel_calls.store(1, Ordering::Relaxed);
        rec.counts.sampled_calls.store(1, Ordering::Relaxed);
        rec.counts.sampled_cycles.store(cycles, Ordering::Relaxed);
    }

    #[test]
    fn the_expected_compile_time_is_the_sum_of_the_class_averages() {
        let cache = small_cache();
        let plan = NativePlan {
            entries: Box::new([
                NativeStage::new(0, KernelClass::MultiFilter),
                NativeStage::new(1, KernelClass::LayoutDecode),
            ]),
        };
        assert_eq!(
            cache.expected_compile_ns(&plan),
            None,
            "no seed, no compile yet"
        );
        timed_compile(&cache, KernelClass::MultiFilter, 300);
        timed_compile(&cache, KernelClass::MultiFilter, 100);
        assert_eq!(
            cache.expected_compile_ns(&plan),
            None,
            "one class still unknown"
        );
        timed_compile(&cache, KernelClass::LayoutDecode, 50);
        assert_eq!(cache.expected_compile_ns(&plan), Some(200 + 50));
        assert_eq!(cache.expected_compile_ns(&NativePlan::default()), Some(0));
    }

    #[test]
    fn a_plan_asks_at_the_first_run_end_where_the_estimate_passes_and_not_before() {
        let cache = small_cache();
        let rec = record(b"earns");
        assert!(!cache.earns_compile(&rec), "no plan selected yet");
        rec.set_native_plan(one_stage_plan());
        assert!(
            cache.earns_compile(&rec),
            "first compile of the class in this process: asked without the test"
        );
        timed_compile(&cache, KernelClass::MultiFilter, 1_000);
        assert!(
            !cache.earns_compile(&rec),
            "known compile time, no sampled call"
        );
        spent(&cache, &rec, 999);
        assert!(
            !cache.earns_compile(&rec),
            "999 ns spent against a 1000 ns compile"
        );
        spent(&cache, &rec, 1_000);
        assert!(
            cache.earns_compile(&rec),
            "the estimate passes the expected time"
        );
    }

    #[test]
    fn a_plan_with_no_entry_never_asks() {
        let cache = small_cache();
        let rec = record(b"empty");
        rec.set_native_plan(NativePlan::default());
        spent(&cache, &rec, u64::MAX / 4);
        assert!(!cache.earns_compile(&rec));
    }

    #[test]
    fn waiting_requests_are_compiled_in_order_of_their_current_estimates() {
        let cache = small_cache();
        // The frozen `use_count + rows_processed` of the old push would order these cold, warm,
        // hot; their estimates order them hot, cold, warm.
        let cold = requested(&cache, b"cold", 500, 9_000);
        let warm = requested(&cache, b"warm", 100, 1_000);
        let hot = requested(&cache, b"hot", 900, 1);
        let mut order = Vec::new();
        while let Some(rec) = cache.pick_hottest() {
            order.push(if Arc::ptr_eq(&rec, &cold) {
                "cold"
            } else if Arc::ptr_eq(&rec, &warm) {
                "warm"
            } else {
                assert!(Arc::ptr_eq(&rec, &hot));
                "hot"
            });
        }
        assert_eq!(order, ["hot", "cold", "warm"]);
        assert!(!cache.run_compile_request(None), "the queue is empty");
    }

    #[test]
    fn a_push_back_into_a_full_queue_releases_the_claim_counts_the_drop_and_a_later_run_asks_again()
    {
        let cache = small_cache();
        let first = requested(&cache, b"first", 10, 0);
        let second = requested(&cache, b"second", 20, 0);
        // A worker fills the queue while the scan holds one request: the push-back finds it full.
        let held = cache.dequeue_compile().unwrap();
        fill_compiles(&cache);
        assert!(cache.compile_requests.is_full());
        assert!(!cache.push_compile_request(Arc::clone(&held)));
        assert_eq!(cache.dropped_jobs.load(Ordering::Relaxed), 1);
        assert!(
            held.try_claim_compile(),
            "the drop released the claim, so the plan asks again"
        );
        drop((first, second));
    }

    #[test]
    fn job_status_counts_queued_requests_and_moves_jobs_run() {
        let cache = small_cache();
        assert_eq!(cache.job_status(), JobStatus::default());
        assert!(cache.submit_add(record(b"add")));
        let _ = requested(&cache, b"asks", 1, 0);
        let st = cache.job_status();
        assert_eq!((st.queued, st.compiles_waiting, st.jobs_run), (1, 1, 0));
        let (d, l) = (
            Arc::new(StandardDialect::new()) as Arc<dyn Dialect>,
            Arc::new(LayoutRegistry::new()),
        );
        // Turn 0 tries the job queue first, turn 1 the compile queue: both run, in that order.
        assert!(cache.run_job(None, 1, &d, &l));
        assert_eq!(cache.job_status().queued, 0);
        assert_eq!(cache.job_status().compiles_waiting, 1);
        assert!(cache.run_job(None, 1, &d, &l));
        let st = cache.job_status();
        assert_eq!((st.queued, st.compiles_waiting, st.jobs_run), (0, 0, 2));
        assert!(!cache.run_job(None, 1, &d, &l));
        assert_eq!(
            cache.job_status().jobs_run,
            2,
            "no job ran, so the count stays"
        );
    }

    #[test]
    fn neither_queue_starves_the_other() {
        let cache = small_cache();
        let (d, l) = (
            Arc::new(StandardDialect::new()) as Arc<dyn Dialect>,
            Arc::new(LayoutRegistry::new()),
        );
        for i in 0..4u8 {
            assert!(cache.submit_add(record(&[i])));
            let _ = requested(&cache, &[b'r', i], 1, 0);
        }
        let mut seen = Vec::new();
        for _ in 0..8 {
            let before = cache.job_status();
            assert!(cache.run_job(None, 1, &d, &l));
            let after = cache.job_status();
            seen.push(after.queued < before.queued);
        }
        // Alternating turns: a job from the job queue, then a compile request, and so on.
        assert_eq!(seen, [true, false, true, false, true, false, true, false]);
    }
}
