//! One shared lock-free query cache (`HopscotchMap` + `ArrayQueue` jobs + `.sgax` segments).
//!
//! Workers ONLY call [`QueryCache::lookup`], [`QueryCache::submit_add`], and
//! [`QueryCache::request_compile`], touching memory only and never waiting.
//! All index writes, compiles, file I/O, mappings, and unmappings run inside [`QueryCache::run_job`].

use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering, fence};
use std::sync::Arc;
use std::time::Instant;

use kovan::CachePadded;
use kovan_map::HopscotchMap;
use kovan_queue::array_queue::ArrayQueue;
use sagax_core::{JobNotifier, Ledger, Result, SagaxError, SimdTier, counter_hz};
use sagax_data::native::NativePlan;
use sagax_jit::{KernelClass, LoadMode, probe_load_mode_with_reason};
use sagax_plan::PlanKey;
use sagax_vm::BytecodeProgram;

use crate::config::CacheConfig;
use crate::dissemination::{
    PlanArtifact, PlanDisseminationCallback, PlanEventKind, artifact_from_record,
    emit_imported_event, emit_record_event,
};
use crate::gate::{COMPILE_NS_SEED, Gate, NativeEntry, select_native};
use crate::record::{PlanCode, PlanRecord, ReleaseQueue};
use crate::sgax_file::{FileOps, OsFileOps};
use crate::store::SegmentStore;

#[path = "cache_jobs.rs"]
mod jobs;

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
    /// Disk bytes of live segment files. An evicted segment is subtracted when it is unlinked,
    /// even while mappings of that segment are still draining.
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
    /// Store acquisitions refused because a background job panicked while holding the store.
    pub store_poisoned_refusals: u64,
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

/// What [`QueryCache::close`] did: performed the close on the calling thread, or handed it
/// off to an in-flight background store job whose [`StoreGuard`] finishes it when the job ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CloseOutcome {
    /// This call finished the close: the directory lock is released and the index is empty. Code a
    /// thread is still reading stays mapped and charged until that thread is done; then
    /// [`QueryCache::drain_closed_releases`] returns it.
    Closed,
    /// A background store job held the store (or a close was already in progress). The call
    /// returned without waiting; the job's [`StoreGuard::drop`] drops the store, clears the
    /// index, flushes retired kernels and drains the release queue on its own thread, after
    /// which [`QueryCache::is_closed`] is true.
    HandedOff,
}

/// Store is open and idle; a background job may claim exclusive access via CAS.
const STORE_OPEN_IDLE: u8 = 0;
/// Store is exclusively held by one background job via [`StoreGuard`].
const STORE_OPEN_BUSY: u8 = 1;
/// [`QueryCache::close`] requested ownership while a background job holds [`StoreGuard`].
const STORE_CLOSING: u8 = 2;
/// The winning closer exclusively owns `store` and is dropping it and clearing the cache.
const STORE_TAKING: u8 = 3;
/// A job holding [`StoreGuard`] unwound on panic; store will not be reused, only dropped by `close`.
const STORE_POISONED: u8 = 4;
/// `store` (and its directory lock) has been taken and dropped, and the cache is empty.
const STORE_CLOSED: u8 = 5;

/// Narrow `Sync` wrapper around `UnsafeCell<Option<SegmentStore>>` so Rust auto-checks every
/// other field of [`QueryCache`] for `Send + Sync`.
struct StoreCell(UnsafeCell<Option<SegmentStore>>);

const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<SegmentStore>();
};

// SAFETY: `SegmentStore` is `Send`, and `QueryCache::store_state` enforces a strict single-owner
// protocol (`Acquire`/`Release` handoff via `StoreGuard` and `finish_close`).
unsafe impl Sync for StoreCell {}

/// Lock-free single-owner guard over [`QueryCache::store`], acquired by CAS on `store_state`.
pub(super) struct StoreGuard<'a> {
    cache: &'a QueryCache,
}

impl StoreGuard<'_> {
    #[inline]
    pub(super) fn get_mut(&mut self) -> &mut Option<SegmentStore> {
        // SAFETY: `StoreGuard` is created only after transitioning `store_state` from
        // `STORE_OPEN_IDLE` to `STORE_OPEN_BUSY` with `Acquire` ordering, granting exclusive
        // mutable access to `self.cache.store` until `Drop` releases it.
        unsafe { &mut *self.cache.store.0.get() }
    }
}

impl Drop for StoreGuard<'_> {
    fn drop(&mut self) {
        let next = if std::thread::panicking() {
            STORE_POISONED
        } else {
            STORE_OPEN_IDLE
        };
        if self
            .cache
            .store_state
            .compare_exchange(STORE_OPEN_BUSY, next, Ordering::Release, Ordering::Relaxed)
            .is_ok()
        {
            return;
        }
        // `close()` moved `STORE_OPEN_BUSY -> STORE_CLOSING` while we held the guard. Finish
        // the close on this thread, even on unwind, so no thread ever waits for another.
        if self
            .cache
            .store_state
            .compare_exchange(
                STORE_CLOSING,
                STORE_TAKING,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
        {
            if next == STORE_POISONED {
                // The job is already unwinding: a second panic leaving this drop would abort the
                // process, so one from the host's ledger stops here. The job's own panic goes on.
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    self.cache.finish_close();
                }));
            } else {
                self.cache.finish_close();
            }
        }
    }
}

/// Result of attempting a non-blocking lock-free acquisition of [`QueryCache::store`].
pub(super) enum StoreAcquire<'a> {
    Acquired(StoreGuard<'a>),
    Busy,
    Closed,
}

#[cold]
#[inline(never)]
fn cache_closed_err() -> SagaxError {
    SagaxError::CacheClosed
}

/// Single shared query cache owned by an `Engine`.
pub struct QueryCache {
    /// Early refusal flag set at the start of [`QueryCache::close`] (and cache drop): every new
    /// job, prepare miss, submitted record, compile and verify request refuses when it is set.
    /// It is padded to its own cache line so the per-hit read never shares a line with
    /// `store_state`, which jobs write, or with `index`.
    closed: CachePadded<AtomicBool>,
    /// Lock-free ownership state machine (`STORE_*`) guarding exclusive access to `store` and
    /// publishing the final closed state. Padded to its own cache line: every `run_job` writes
    /// it, no query hit path touches it.
    store_state: CachePadded<AtomicU8>,
    index: HopscotchMap<PlanKey, Arc<PlanRecord>, rapidhash::fast::GlobalState>,
    config: CacheConfig,
    jobs: ArrayQueue<CacheJob>,
    /// Entries in `jobs`: the queue has no length of its own.
    jobs_len: AtomicUsize,
    compiles_len: AtomicUsize,
    /// Compile requests, answered hottest first by the estimate read when a job picks; a queue of
    /// their own so adds and checks never wait behind a scan of requests.
    compile_requests: ArrayQueue<Arc<PlanRecord>>,
    /// Jobs run since start; its parity is the turn that picks which queue a job tries first.
    jobs_run: AtomicU64,
    release_queue: Arc<ReleaseQueue>,
    notifier: Arc<dyn JobNotifier>,
    ledger: Arc<dyn Ledger>,
    /// Exclusive handle to the disk segment store. Workers never touch `store` or `store_state`;
    /// background jobs claim it via CAS (`STORE_OPEN_IDLE -> STORE_OPEN_BUSY`); [`QueryCache::close`]
    /// either takes it itself or hands the finish to the in-flight [`StoreGuard::drop`].
    store: StoreCell,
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
    store_poisoned_refusals: AtomicU64,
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
        // A first open of a new directory must probe the same directory the store will use: make
        // the directory before probing, so the first open does not fall back to Copied and the
        // second pick FromFile.
        if let Some(dir) = config.dir.as_deref()
            && !dir.is_dir()
        {
            let _ = std::fs::create_dir_all(dir);
        }
        let (probed_mode, probed_reason) = probe_load_mode_with_reason(config.dir.as_deref());
        let (resolved_mode, load_mode_reason) = match config.load_mode {
            Some(m) => (m, "explicitly overridden by CacheConfig"),
            None => (probed_mode, probed_reason),
        };
        let release_queue = Arc::new(ReleaseQueue::new(1024));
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
            closed: CachePadded::new(AtomicBool::new(false)),
            store_state: CachePadded::new(AtomicU8::new(STORE_OPEN_IDLE)),
            index: HopscotchMap::with_capacity_and_hasher(
                128,
                rapidhash::fast::GlobalState::default(),
            ),
            config,
            jobs,
            jobs_len: AtomicUsize::new(0),
            compiles_len: AtomicUsize::new(0),
            compile_requests,
            jobs_run: AtomicU64::new(0),
            release_queue,
            notifier,
            ledger,
            store: StoreCell(UnsafeCell::new(store)),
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
            store_poisoned_refusals: AtomicU64::new(0),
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

    /// Count native code that was not used: the ledger refused the memory of a run's native stage
    /// table, or a kernel's entry table was not valid.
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
        if self.refusing() {
            return rec;
        }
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
                fence(Ordering::SeqCst);
                if self.closed.load(Ordering::Acquire) {
                    self.remove_indexed(&rec.key);
                    return rec;
                }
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
        if self.refusing() {
            return false;
        }
        let queued = self.push_job(CacheJob::AddRecord(record));
        if queued {
            self.notifier.nudge();
        }
        queued
    }

    /// Request native compilation for `record` if no request is already in flight. A plan whose
    /// native plan is empty, or not selected yet, never asks.
    pub fn request_compile(&self, record: Arc<PlanRecord>) -> bool {
        if self.refusing() || self.load_mode == LoadMode::InterpreterOnly {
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

    /// Push a compile request, or when closed/full count the drop (if full) and release the claim,
    /// so a later run of the plan asks again. Every push into the compile queue goes through here.
    fn push_compile_request(&self, record: Arc<PlanRecord>) -> bool {
        if self.refusing() {
            if let Some(plan) = record.native_plan() {
                self.release_seeding(plan);
            }
            record.release_compile_claim();
            return false;
        }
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
        if self.refusing() {
            return false;
        }
        let queued = self.push_job(CacheJob::EvictStalePins);
        if queued {
            self.notifier.nudge();
        }
        queued
    }

    /// Request asynchronous verification/mapping of an unverified on-disk kernel. At most one
    /// request is queued per record: later calls return `false` without cloning the handle.
    pub fn request_verify_disk(&self, record: &Arc<PlanRecord>) -> bool {
        if self.refusing()
            || self.load_mode == LoadMode::InterpreterOnly
            || !record.try_claim_verify()
        {
            return false;
        }
        let queued = self.push_job(CacheJob::VerifyDiskCode(Arc::clone(record)));
        if queued {
            self.notifier.nudge();
        }
        queued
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
            store_poisoned_refusals: self.store_poisoned_refusals.load(Ordering::Relaxed),
            avg_compile_ns_by_class: avg,
            load_mode_reason: self.load_mode_reason,
        }
    }

    /// Non-blocking lock-free acquisition of exclusive access to `self.store`.
    /// Must use strong `compare_exchange` (never `_weak`) so a spurious failure on `OPEN_IDLE`
    /// can never be misclassified as `Closed`.
    #[inline]
    pub(super) fn try_acquire_store(&self) -> StoreAcquire<'_> {
        match self.store_state.compare_exchange(
            STORE_OPEN_IDLE,
            STORE_OPEN_BUSY,
            Ordering::Acquire,
            Ordering::Relaxed,
        ) {
            Ok(_) => StoreAcquire::Acquired(StoreGuard { cache: self }),
            Err(STORE_OPEN_BUSY) => StoreAcquire::Busy,
            Err(STORE_POISONED) => {
                self.store_poisoned_refusals.fetch_add(1, Ordering::Relaxed);
                StoreAcquire::Closed
            }
            Err(_) => StoreAcquire::Closed,
        }
    }

    /// Finish a close on the thread that won `STORE_TAKING` (either [`Self::close`] on an idle
    /// or poisoned store, or a [`StoreGuard::drop`] that saw `STORE_CLOSING`): drop the store so
    /// its directory lock is released, discard queued work, clear the index, flush retired
    /// kernels, and drain every deferred release. The final state is set by a panic-safe guard.
    fn finish_close(&self) {
        struct FinishClose<'a>(&'a AtomicU8);
        impl Drop for FinishClose<'_> {
            fn drop(&mut self) {
                self.0.store(STORE_CLOSED, Ordering::Release);
            }
        }
        let _finish = FinishClose(&self.store_state);
        // SAFETY: Only the single thread that transitioned `store_state` to `STORE_TAKING`
        // reaches here, and no `StoreGuard` can be acquired while `store_state != OPEN_IDLE`.
        let store = unsafe { (*self.store.0.get()).take() };
        drop(store);
        while self.dequeue_job().is_some() {}
        while self.dequeue_compile().is_some() {}
        self.clear_index();
        kovan::flush_pending();
        self.drain_releases();
    }

    /// Close the cache without waiting for another thread.
    ///
    /// Sets the early refusal flag (new work is refused from then on) and makes one ownership
    /// transition on `store_state`:
    /// - if no store job holds the store (`STORE_OPEN_IDLE`, or `STORE_POISONED` after a job
    ///   panicked), this call drops the segment store and its `.sgax` directory lock, clears the
    ///   index and returns its ledger bytes, flushes retired native kernels and drains every
    ///   deferred mapping release before returning [`CloseOutcome::Closed`];
    /// - if a background store job holds the store (`STORE_OPEN_BUSY`), it moves the state to
    ///   `STORE_CLOSING` and returns [`CloseOutcome::HandedOff`] at once. The job's
    ///   [`StoreGuard::drop`] then finishes the same close on its own thread once the job ends, so
    ///   a host that calls `close` from a callback inside that job (for example the ledger) does
    ///   not wait on itself.
    ///
    /// [`Self::is_closed`] becomes true only in the final state, once the directory lock is
    /// released and the index is empty. Closing again succeeds and does not wait.
    ///
    /// A query run does not hold an executable mapping across resume calls: each resume reads
    /// the record's native slot under a kovan guard for that call only. Once close clears the
    /// record's slot, later resumes of that run switch to the interpreter and finish with the
    /// same rows; a resume already inside a call keeps its mapping alive until that call returns.
    pub fn close(&self) -> Result<CloseOutcome> {
        // Cold-path Dekker pair with inserters and publishers: publish refusal first, fence, then
        // clear the index; each inserter publishes its insertion, fences, then rechecks refusal
        // and removes itself if it lost the race.
        self.closed.store(true, Ordering::Release);
        fence(Ordering::SeqCst);
        loop {
            match self.store_state.load(Ordering::Acquire) {
                STORE_OPEN_IDLE => {
                    if self
                        .store_state
                        .compare_exchange(
                            STORE_OPEN_IDLE,
                            STORE_TAKING,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        )
                        .is_ok()
                    {
                        self.finish_close();
                        return Ok(CloseOutcome::Closed);
                    }
                }
                STORE_POISONED => {
                    if self
                        .store_state
                        .compare_exchange(
                            STORE_POISONED,
                            STORE_TAKING,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        )
                        .is_ok()
                    {
                        self.finish_close();
                        return Ok(CloseOutcome::Closed);
                    }
                }
                STORE_OPEN_BUSY => {
                    if self
                        .store_state
                        .compare_exchange(
                            STORE_OPEN_BUSY,
                            STORE_CLOSING,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        )
                        .is_ok()
                    {
                        return Ok(CloseOutcome::HandedOff);
                    }
                }
                STORE_CLOSED => return Ok(CloseOutcome::Closed),
                STORE_CLOSING | STORE_TAKING => return Ok(CloseOutcome::HandedOff),
                _ => return Ok(CloseOutcome::HandedOff),
            }
        }
    }

    /// Whether the close has reached its final state: the directory lock is released and the
    /// cache is empty. False while a close has been handed off to a store job that still holds
    /// the store.
    #[inline(always)]
    pub fn is_closed(&self) -> bool {
        self.store_state.load(Ordering::Acquire) == STORE_CLOSED
    }

    /// Early refusal flag: true from the start of [`Self::close`] (or drop), used by this cache
    /// and by engine entry points to refuse new work immediately.
    #[inline(always)]
    fn refusing(&self) -> bool {
        self.closed.load(Ordering::Relaxed)
    }

    /// Refuse work on a closing or closed cache with [`SagaxError::CacheClosed`], so a host or a
    /// kept plan that outlived the close gets a typed error rather than a run against a released
    /// directory.
    #[inline(always)]
    pub fn ensure_open(&self) -> Result<()> {
        if self.refusing() {
            return Err(cache_closed_err());
        }
        Ok(())
    }

    /// Flush kovan and drain any deferred mapping releases that arrived after [`close`](Self::close).
    /// Returns `true` if at least one release was drained.
    pub fn drain_closed_releases(&self) -> bool {
        kovan::flush_pending();
        self.drain_releases()
    }

    /// Remove every record from `index`, clearing its native slot and returning its accounted
    /// memory bytes to both `memory_used` and `ledger`. Removes while iterating (one record at a
    /// time, no collected key list) and passes again only while a pass removed something. It never
    /// loops on the map's length: another thread's removal lowers that counter after taking the
    /// entry, so waiting for zero would be waiting for that thread. An insertion that lost the
    /// close race removes itself.
    fn clear_index(&self) {
        let mut removed = true;
        while removed {
            removed = false;
            for (key, _) in self.index.iter() {
                removed |= self.remove_indexed(&key);
            }
        }
    }

    /// Release every mapping, ledger byte, and unlinked disk byte the release queue still holds.
    /// Returns `true` if at least one release was processed.
    fn drain_releases(&self) -> bool {
        self.release_queue.drain_all()
    }
}

const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<QueryCache>();
};

// `closed` and `store_state` are each padded to their own cache line; this compile-time check
// documents that a hit path reading `closed` never shares a line with a job writing `store_state`.
const _: () = {
    let closed = core::mem::offset_of!(QueryCache, closed);
    let state = core::mem::offset_of!(QueryCache, store_state);
    let line = core::mem::align_of::<CachePadded<u8>>();
    assert!(closed / line != state / line);
};

impl Drop for QueryCache {
    fn drop(&mut self) {
        self.closed.store(true, Ordering::Release);
        fence(Ordering::SeqCst);
        self.store_state.store(STORE_CLOSED, Ordering::Release);
        let _ = self.store.0.get_mut().take();
        while self.dequeue_job().is_some() {}
        while self.dequeue_compile().is_some() {}
        // The index goes as a whole: `memory_used` is what its records hold of the ledger, so no walk
        // over them is needed. Dropping a record drops its native code into the release queue.
        let held = usize::try_from(*self.memory_used.get_mut()).unwrap_or(usize::MAX);
        if held > 0 {
            self.ledger.release(held);
        }
        self.index.clear();
        kovan::flush_pending();
        self.drain_releases();
    }
}

#[cfg(test)]
#[path = "cache_repair_tests.rs"]
mod repair_tests;

#[cfg(test)]
#[path = "cache_unit_tests.rs"]
mod tests;
