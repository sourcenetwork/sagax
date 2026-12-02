//! One shared lock-free query cache (`HopscotchMap` + `ArrayQueue` jobs + `.sgax` segments).
//!
//! Workers ONLY call [`QueryCache::lookup`], [`QueryCache::submit_add`], and
//! [`QueryCache::request_compile`], touching memory only and never waiting.
//! All index writes, compiles, file I/O, mappings, and unmappings run inside [`QueryCache::run_job`].

use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use kovan_map::HopscotchMap;
use kovan_queue::array_queue::ArrayQueue;
use sagax_core::{JobNotifier, Ledger, Result};
use sagax_jit::compiler::NativeFilterTerm;
use sagax_jit::{CompiledKernel, ExecutableMapping, JitCompiler, LoadMode, probe_load_mode};
use sagax_plan::PlanKey;

use crate::config::CacheConfig;
use crate::record::{LoadedKernel, MappingRelease, PlanRecord, SegmentMapping};
use crate::sgax_file::{FileOps, OsFileOps};
use crate::store::{RecoveredRecord, SegmentStore};

/// Compilation hint telling the background compiler which kernel shape to compile.
#[derive(Clone, Debug)]
pub enum CompileSpec {
    /// Compile a multi-part `i64` filter kernel.
    MultiFilter(Vec<NativeFilterTerm>),
    /// Compile a fixed-width row decode kernel.
    FixedDecode {
        /// Number of `i64` fields.
        num_fields: u16,
    },
    /// Compile a multi-column key hash kernel.
    KeyHash,
}

/// Bounded job unit queued onto the cache's lock-free `ArrayQueue`.
#[derive(Debug)]
pub enum CacheJob {
    /// Insert a newly lowered record into the shared index (trimming coldest records first).
    AddRecord(Arc<PlanRecord>),
    /// Compile `record` to native machine code using `spec` (or load/verify its persisted code).
    CompilePlan {
        /// Target plan record.
        record: Arc<PlanRecord>,
        /// Kernel specialization.
        spec: CompileSpec,
    },
    /// Verify and load a recovered record's on-disk code.
    VerifyDiskCode(Arc<PlanRecord>),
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
}

/// Single shared query cache owned by an `Engine`.
pub struct QueryCache {
    config: CacheConfig,
    index: HopscotchMap<PlanKey, Arc<PlanRecord>, rapidhash::fast::GlobalState>,
    jobs: ArrayQueue<CacheJob>,
    release_queue: Arc<ArrayQueue<MappingRelease>>,
    notifier: Arc<dyn JobNotifier>,
    ledger: Arc<dyn Ledger>,
    store_busy: AtomicBool,
    store: UnsafeCell<Option<SegmentStore>>,
    load_mode: LoadMode,
    memory_used: AtomicU64,
    disk_allocated: Arc<AtomicU64>,
    hits: AtomicU64,
    misses: AtomicU64,
    compiles: AtomicU64,
    compile_rejections: AtomicU64,
    dropped_jobs: AtomicU64,
    write_failures: AtomicU64,
    stray_files: u64,
    tick: AtomicU64,
    pending_recovery: ArrayQueue<RecoveredRecord>,
}

// SAFETY: Workers only touch wait-free `index.get`, lock-free `ArrayQueue`, and atomics.
// `store` is accessed ONLY while holding `store_busy` via `compare_exchange(false, true, ...)`.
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
        let resolved_mode = config
            .load_mode
            .unwrap_or_else(|| probe_load_mode(config.dir.as_deref()));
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
            release_queue,
            notifier,
            ledger,
            store_busy: AtomicBool::new(false),
            store: UnsafeCell::new(store),
            load_mode: resolved_mode,
            memory_used: AtomicU64::new(0),
            disk_allocated,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            compiles: AtomicU64::new(0),
            compile_rejections: AtomicU64::new(0),
            dropped_jobs: AtomicU64::new(0),
            write_failures: AtomicU64::new(0),
            stray_files,
            tick: AtomicU64::new(1),
            pending_recovery,
        })
    }

    /// Resolved executable loading mode.
    pub fn load_mode(&self) -> LoadMode {
        self.load_mode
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
        if self
            .jobs
            .push(CacheJob::CompilePlan {
                record: Arc::clone(&record),
                spec,
            })
            .is_ok()
        {
            self.notifier.nudge();
            true
        } else {
            // Dropped because queue is full: release flag so a future run can ask again.
            record.release_compile_claim();
            self.dropped_jobs.fetch_add(1, Ordering::Relaxed);
            false
        }
    }

    /// Queue any recovered segment records back into the index on startup (used by `run_job`).
    pub fn pop_recovered_raw(&self) -> Option<RecoveredRecord> {
        self.pending_recovery.pop()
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
                if rel.segment_id == 0 {
                    // Copied mode memory charged to ledger.
                    self.ledger.release(rel.mapped_len);
                }
            }
            if rel.disk_bytes_to_release > 0 {
                self.disk_allocated
                    .fetch_sub(rel.disk_bytes_to_release, Ordering::AcqRel);
            }
        }
        if drained_release {
            return true;
        }

        // 2. Recover one startup `.sgax` record if any remain.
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

        // 3. Pop one queued job.
        let Some(job) = self.jobs.pop() else {
            return false;
        };

        match job {
            CacheJob::AddRecord(rec) => {
                self.insert_with_memory_bound(rec);
            }
            CacheJob::CompilePlan { record, spec } => {
                self.handle_compile_job(record, spec, compiler);
            }
            CacheJob::VerifyDiskCode(record) => {
                self.handle_verify_disk(record, compiler);
            }
            CacheJob::PersistAndLoad { record, kernel } => {
                self.handle_persist_and_load(record, kernel);
            }
        }
        true
    }

    fn insert_with_memory_bound(&self, rec: Arc<PlanRecord>) {
        let need = rec.memory_bytes as u64;
        if need > self.config.max_memory {
            return;
        }
        while self.memory_used.load(Ordering::Acquire) + need > self.config.max_memory {
            // Find coldest record in index and remove it.
            let mut coldest: Option<(PlanKey, Arc<PlanRecord>, u64)> = None;
            for entry in self.index.iter() {
                let tick = entry.1.last_used_tick.load(Ordering::Relaxed);
                if coldest.as_ref().is_none_or(|(_, _, ct)| tick < *ct) {
                    coldest = Some((entry.0.clone(), Arc::clone(&entry.1), tick));
                }
            }
            let Some((old_key, old_rec, _)) = coldest else {
                break;
            };
            if let Some(removed) = self.index.remove(old_key.as_bytes()) {
                removed.in_index.store(false, Ordering::Release);
                removed.native_slot.store_none();
                self.memory_used
                    .fetch_sub(removed.memory_bytes as u64, Ordering::AcqRel);
                self.ledger.release(removed.memory_bytes);
            } else {
                let _ = old_rec;
                break;
            }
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
        let rec = Arc::new(PlanRecord::new(
            r.plan_key,
            r.plan_bytes.into_boxed_slice(),
            Arc::new(program),
            r.bytecode_bytes.len(),
        ));
        if let Some(loc) = recov.disk_loc {
            let tag_matches = compiler.is_some_and(|c| loc.code_tag.matches(c.tag()));
            if tag_matches {
                rec.disk_loc.store_some(loc);
                if self.config.warm_on_open {
                    let _ = self.jobs.push(CacheJob::VerifyDiskCode(Arc::clone(&rec)));
                }
            }
        }
        self.insert_with_memory_bound(rec);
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
            return;
        }
        if self
            .store_busy
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            // Another write/store job is running: re-queue cleanly without spinning.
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
        if let Some(Ok(loaded)) = res {
            record.native_slot.store_some(loaded);
        }
    }

    fn handle_compile_job(
        &self,
        record: Arc<PlanRecord>,
        spec: CompileSpec,
        compiler: Option<&JitCompiler>,
    ) {
        // If disk code is already recorded and matches CodeTag, load & verify instead of recompiling.
        if let Some(loc_guard) = record.disk_loc.load() {
            let loc = (*loc_guard).clone();
            drop(loc_guard);
            if compiler.is_some_and(|c| loc.code_tag.matches(c.tag())) {
                self.handle_verify_disk(record, compiler);
                return;
            }
        }

        let Some(comp) = compiler else {
            return;
        };

        let compiled = match &spec {
            CompileSpec::MultiFilter(terms) => comp.compile_multi_filter(terms),
            CompileSpec::FixedDecode { num_fields } => comp.compile_fixed_decode(*num_fields),
            CompileSpec::KeyHash => comp.compile_key_hash(),
        };
        let kernel = match compiled {
            Ok(k) => {
                self.compiles.fetch_add(1, Ordering::Relaxed);
                k
            }
            Err(_) => {
                // Leave `compile_requested` set so a rejected kernel never retries repeatedly.
                self.compile_rejections.fetch_add(1, Ordering::Relaxed);
                return;
            }
        };

        if self.config.dir.is_some() {
            self.handle_persist_and_load(record, kernel);
        } else {
            // Memory-only cache: copy into anonymous RX memory charged to ledger.
            if self.load_mode != LoadMode::Copied {
                return;
            }
            if self.ledger.try_reserve(kernel.code.len()).is_err() {
                return;
            }
            if let Ok(map) = ExecutableMapping::from_copied_bytes(&kernel.code) {
                let (ptr, mlen) = map.into_raw();
                let mapping = Arc::new(SegmentMapping::new(
                    ptr,
                    mlen,
                    0,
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
            } else {
                self.ledger.release(kernel.code.len());
            }
        }
    }

    fn handle_persist_and_load(&self, record: Arc<PlanRecord>, kernel: CompiledKernel) {
        if self
            .store_busy
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            let _ = self.jobs.push(CacheJob::PersistAndLoad { record, kernel });
            return;
        }
        let res = {
            let store_opt = unsafe { &mut *self.store.get() };
            store_opt
                .as_mut()
                .map(|st| st.write_batch(&[(Arc::clone(&record), kernel)], &*self.ledger))
        };
        self.store_busy.store(false, Ordering::Release);

        match res {
            Some(Ok(loaded_list)) => {
                for (r, lk) in loaded_list {
                    r.native_slot.store_some(lk);
                }
            }
            Some(Err(_)) | None => {
                // Leave `compile_requested` set on failed write so failing disk does not re-compile.
                self.write_failures.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Return current atomic metrics snapshot.
    pub fn metrics(&self) -> CacheMetrics {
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
        }
    }
}

impl Drop for QueryCache {
    fn drop(&mut self) {
        // Clear index before dropping release_queue/store so mappings queue cleanly, then drain unmaps.
        self.index.clear();
        kovan::flush_pending();
        while let Some(rel) = self.release_queue.pop() {
            if rel.ptr != 0 && rel.mapped_len > 0 {
                unsafe { ExecutableMapping::unmap_raw(rel.ptr as *mut u8, rel.mapped_len) };
                if rel.segment_id == 0 {
                    self.ledger.release(rel.mapped_len);
                }
            }
            if rel.disk_bytes_to_release > 0 {
                self.disk_allocated
                    .fetch_sub(rel.disk_bytes_to_release, Ordering::AcqRel);
            }
        }
    }
}
